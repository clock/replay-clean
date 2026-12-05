"""Stream replay captures through a repair filter and encode an SDR MP4."""

import errno
import json
import math
import os
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .repair import TemporalRepair


def _file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a local video file: {path}")
    return str(path)


def _run(args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"{args[0]} failed")
    return result.stdout


def _metadata(source):
    info = json.loads(_run([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,time_base,color_transfer,"
        "color_primaries,color_space,pix_fmt,sample_aspect_ratio,start_pts,duration_ts:stream_side_data=rotation:"
        "stream_disposition=attached_pic:format=start_time",
        "-of", "json", _file(source),
    ]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError(f"No video stream in {source}")
    video["audio_codecs"] = [s["codec_name"] for s in info["streams"] if s["codec_type"] == "audio"]
    rotation = next((item["rotation"] for item in video.get("side_data_list", []) if "rotation" in item), 0)
    if rotation % 180 == 90:
        video["width"], video["height"] = video["height"], video["width"]
        sar = video.get("sample_aspect_ratio", "1:1").split(":")
        if len(sar) == 2 and all(n.isdigit() and int(n) > 0 for n in sar):
            video["sample_aspect_ratio"] = ":".join(reversed(sar))
    return video, Fraction(info["format"].get("start_time", "0"))


def probe_geometry(source: Path) -> tuple[tuple[int, int], Fraction]:
    """Return display-oriented raster dimensions and sample aspect ratio."""
    video, _ = _metadata(source)
    sar = video.get("sample_aspect_ratio", "1:1")
    aspect = Fraction(sar.replace(":", "/")) if sar not in ("0:1", "N/A") else Fraction(1)
    return (video["width"], video["height"]), aspect


def probe_size(source: Path) -> tuple[int, int]:
    """Read the dimensions after FFmpeg applies the capture’s display rotation."""
    return probe_geometry(source)[0]


_HDR_PEAKS = {"smpte2084": 100, "arib-std-b67": 10}


def _decode_args(source, video):
    args = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-threads", "2", "-filter_threads", "1",
        "-i", _file(source), "-map", "0:V:0",
    ]
    transfer = video.get("color_transfer")
    if transfer in _HDR_PEAKS:
        filters = _run(["ffmpeg", "-hide_banner", "-filters"]).split()
        if b"zscale" not in filters or b"tonemap" not in filters:
            raise RuntimeError("HDR conversion needs an FFmpeg build with the zscale and tonemap filters.")
        linear = "zscale=t=linear:p=bt709:m=gbr:r=full:npl=100"
        if video.get("color_primaries") in (None, "unknown"):
            linear += ":pin=bt2020"
        if video.get("color_space") in (None, "unknown"):
            rgb_input = video["pix_fmt"].startswith(("rgb", "bgr", "gbr"))
            linear += ":min=gbr" if rgb_input else ":min=bt2020nc"
        # Linear floating-point conversion keeps highlights above SDR white.
        # Fixed reference peaks avoid exposure changes from frame to frame.
        tone = f"tonemap=tonemap=hable:peak={_HDR_PEAKS[transfer]}:desat=0"
        display = "zscale=t=bt709:m=gbr:r=full:dither=error_diffusion,format=gbrp"
        args.extend(["-vf", f"{linear},format=gbrpf32le,{tone},{display}"])
    return args


def _raw_output():
    return ["-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]


def frame_at(source: Path, seconds: float) -> np.ndarray:
    """Read the first frame at or after the requested capture time (seconds)."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Preview time must be a finite, nonnegative number of seconds.")
    video, _ = _metadata(source)
    width, height = video["width"], video["height"]
    cmd = _decode_args(source, video)
    # Input seeking decodes forward from the preceding keyframe.
    index = cmd.index("-i")
    cmd[index:index] = ["-ss", f"{seconds:.9f}"]
    raw = _run(cmd + ["-frames:v", "1"] + _raw_output())
    if len(raw) != width * height * 3:
        raise ValueError(f"No frame found at {seconds:g}s in {source}")
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()


@contextmanager
def _pipe(args, **kwargs):
    """Drain diagnostics to disk even when video pipes are full. Reap on all exits."""
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, stderr=log, **kwargs)
        try:
            try:
                yield proc
            except BrokenPipeError as error:
                proc.wait()
                log.seek(0)
                raise RuntimeError(log.read(8192).decode(errors="replace") or "Media pipe closed.") from error
            if proc.stdin:
                proc.stdin.close()
            if proc.wait():
                log.seek(0)
                raise RuntimeError(log.read(8192).decode(errors="replace") or f"{args[0]} failed")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stdout:
                proc.stdout.close()
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass


@dataclass
class _Timeline:
    timestamps: np.ndarray  # Relative to the first displayed frame.
    time_base: Fraction
    start: Fraction
    last_duration: Fraction
    rate: Fraction | None

    @property
    def typical_fps(self):
        if self.rate:
            return float(self.rate)
        interval = np.median(np.diff(self.timestamps)) if len(self.timestamps) > 1 else None
        return 1 / (float(interval * self.time_base) if interval is not None else float(self.last_duration))

    def matches(self, other):
        if len(self.timestamps) != len(other.timestamps):
            return False
        # Captures with different muxer clocks may round the same event in
        # opposite directions. Never accept a displacement of a whole frame.
        tolerance = max(self.time_base, other.time_base)
        if self.rate and other.rate:
            return self.rate == other.rate
        for timing in (self, other):
            if len(timing.timestamps) > 1:
                tolerance = min(tolerance, int(np.diff(timing.timestamps).min()) * timing.time_base / 3)
        error = self.timestamps * float(self.time_base) - other.timestamps * float(other.time_base)
        return (np.max(np.abs(error)) <= float(tolerance) + 1e-9
                and abs(self.last_duration - other.last_duration) <= tolerance)


def _timing(source, video):
    # Read decoded frames in presentation order: some codecs combine multiple
    # frames in one packet, or drop leading packets through a container edit.
    command = [
        "ffprobe", "-v", "error", "-threads", "2", "-select_streams", "V:0",
        "-show_frames", "-show_entries", "frame=best_effort_timestamp,duration,pkt_duration",
        "-of", "compact", _file(source),
    ]
    def records(lines):
        for line in lines:
            if line.startswith(b"frame|"):
                fields = dict(entry.split(b"=", 1) for entry in line.strip().split(b"|") if b"=" in entry)
                pts = fields.get(b"best_effort_timestamp", b"N/A")
                duration = fields.get(b"duration", fields.get(b"pkt_duration", b"0"))
                yield (int(pts) if pts != b"N/A" else missing,
                       int(duration) if duration != b"N/A" else 0)

    missing = np.iinfo(np.int64).min
    with _pipe(command, stdout=subprocess.PIPE) as proc:
        frames = np.fromiter(records(proc.stdout), dtype=[("pts", "i8"), ("duration", "i8")])
    if not frames.size:
        raise ValueError(f"No displayable video frames in {source}")
    ticks = Fraction(video["time_base"])
    rates = [Fraction(video[key]) for key in ("r_frame_rate", "avg_frame_rate")
             if video.get(key) not in (None, "0/0", "0/1")]
    times = frames["pts"].copy()
    unavailable = times == missing
    if unavailable.all() and rates:
        return _Timeline(np.arange(len(times)), 1/rates[0], Fraction(0), 1/rates[0], rates[0])
    if unavailable.any():
        raise ValueError("Capture is missing frame presentation timestamps.")
    first = int(times[0])
    times -= first
    start = first * ticks
    last = int(frames["duration"][-1]) * ticks
    if video.get("duration_ts") is not None:
        end = (int(video.get("start_pts", first)) + int(video["duration_ts"]) - first) * ticks
        if end > int(times[-1]) * ticks:
            last = end - int(times[-1]) * ticks

    # Restore exact CFR for coarse container clocks (e.g. 23.976 fps in
    # millisecond WebM). Gaps or an extended final hold take the VFR path.
    rates.extend(Fraction(n, 1001) for n in (24000, 30000, 60000, 120000))
    for rate in dict.fromkeys(rates):
        if rate <= 0:
            continue
        step = 1 / (rate * ticks)
        expected = np.arange(times.size) * float(step)
        tolerance = 0.001 if step.denominator == 1 else 1.001
        errors = expected - times
        if (np.ptp(errors) <= tolerance
                and (last <= 0 or abs(last - 1/rate) <= tolerance * ticks)):
            return _Timeline(times, ticks, start, 1/rate, rate)
    if (np.diff(times) <= 0).any():
        raise ValueError("Variable-rate capture has duplicate or non-increasing frame timestamps.")
    if last <= 0:
        last = int(times[-1] - times[-2]) * ticks if len(times) > 1 else 1 / rates[0]
    return _Timeline(times, ticks, start, last, None)


@contextmanager
def _timestamped_pipe(pipe, width, height, timing):
    # Rawvideo on its own carries no PTS. A NUT stream wraps the same BGR bytes
    # in timestamped packets. No second video encode or temporary raw file.
    import av

    with av.open(pipe, mode="w", format="nut") as container:
        stream = container.add_stream("rawvideo", rate=1 / timing.last_duration)
        stream.width, stream.height = width, height
        stream.pix_fmt = "bgr24"
        stream.time_base = stream.codec_context.time_base = timing.time_base

        def write(frame, index):
            packet = av.Packet(np.ascontiguousarray(frame))
            packet.stream = stream
            packet.time_base = timing.time_base
            packet.pts = packet.dts = int(timing.timestamps[index])
            container.mux(packet)

        yield write


def _read_frame(stream, shape):
    size = math.prod(shape)
    raw = stream.read(size)
    if len(raw) != size:
        raise RuntimeError("Video ended before all expected frames could be decoded.")
    return np.frombuffer(raw, np.uint8).reshape(shape)


def _encode_args(source, temp, video, timing, offset):
    rate = timing.rate
    # Preserve fractional frame intervals and A/V offsets through MP4 muxing.
    clock = math.lcm(rate.numerator if rate else timing.time_base.denominator, 1000)
    if clock > 2_147_483_647:
        clock = rate.numerator if rate else timing.time_base.denominator
    ticks = round(offset * clock)
    sar = video.get("sample_aspect_ratio", "1:1").replace(":", "/")
    if sar in ("N/A", "0/1"):
        sar = "1/1"
    filters = f"scale=out_color_matrix=bt709,setsar={sar},settb=1/{clock},setpts=PTS+{ticks}"
    hdr = video.get("color_transfer") in _HDR_PEAKS
    if hdr:
        filters += ",setparams=color_trc=bt709:color_primaries=bt709:colorspace=bt709:range=limited"
    raw_input = (["-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
                  f"{video['width']}x{video['height']}", "-framerate", str(rate)]
                 if rate else ["-f", "nut"])
    odd_size = video["width"] % 2 or video["height"] % 2
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-filter_threads", "1",
        *raw_input, "-i", "pipe:0", "-i", _file(source),
        "-map", "0:v:0", "-map", "1:a?", "-vf", filters, "-fps_mode", "passthrough",
        "-c:v", "libx264", "-threads:v", "4", "-preset", "veryfast", "-crf", "16",
        "-enc_time_base", f"1/{clock}", "-video_track_timescale", str(clock),
        "-pix_fmt", "yuv444p" if odd_size else "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
    ]
    if not rate:
        # B-frame reordering invents DTS intervals and changes the trailing
        # sample duration on some MP4 muxers. Preserve the final hold exactly.
        final_ticks = max(1, round(timing.last_duration * clock))
        cmd.extend(["-bf", "0", "-bsf:v", f"setts=pts=PTS:dts=DTS:duration={final_ticks}"])
    for option, field in (("-color_trc", "color_transfer"), ("-color_primaries", "color_primaries")):
        value = "bt709" if hdr else video.get(field)
        if value and value != "unknown":
            cmd.extend([option, value])
    for index, codec in enumerate(video["audio_codecs"]):
        if codec in ("aac", "alac"):
            cmd.extend([f"-c:a:{index}", "copy"])
        else:
            cmd.extend([f"-c:a:{index}", "aac", f"-b:a:{index}", "192k"])
    return cmd + ["-movflags", "+faststart", "-f", "mp4", str(temp)]


def clean(
    source: Path, output: Path, mask: np.ndarray, *,
    plate: Path | None = None, model: Path | None = None, matte=None,
) -> None:
    """Export a new MP4. Nonzero mask pixels are repaired or copied from an aligned plate."""
    if model is not None and plate is not None:
        raise ValueError("Choose one repair method: a clean plate or an inpainting model.")
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output filename must end in .mp4")
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists: {output}")
    video, origin = _metadata(source)
    width, height = video["width"], video["height"]
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != (height, width):
        raise ValueError(f"Expected a uint8 mask with shape ({height}, {width}).")
    selected = mask != 0
    if not np.any(selected):
        raise ValueError("The mask must select some pixels.")
    if plate is None and np.all(selected):
        raise ValueError("Single-capture repair needs unmasked scene pixels.")
    timing = _timing(source, video)
    count = len(timing.timestamps)
    if plate is not None:
        plate_video, _ = _metadata(plate)
        if (plate_video["width"], plate_video["height"]) != (width, height):
            raise ValueError("The clean plate must have the same dimensions as the source.")
        if not timing.matches(_timing(plate, plate_video)):
            raise ValueError("The clean plate must have matching frame timestamps and frame count.")

    residual = matte.mask if matte is not None and plate is None else mask
    repair = None
    if model is not None and residual.any():
        from .lama import LamaRepair
        repair = LamaRepair(residual, model)
    elif plate is None and residual.any():
        repair = TemporalRepair(residual, fps=timing.typical_fps)

    # A sibling temp file keeps writes local and publication atomic. link() also
    # prevents a concurrent export to the same destination from being overwritten.
    with tempfile.TemporaryDirectory(prefix=".replay-clean-", dir=output.parent) as temp_dir:
        temp = Path(temp_dir) / "encoded.mp4"
        with ExitStack() as stack:
            def decoder(path, info):
                cmd = _decode_args(path, info) + _raw_output()
                return stack.enter_context(_pipe(cmd, stdout=subprocess.PIPE)).stdout

            frames = decoder(source, video)
            plates = decoder(plate, plate_video) if plate is not None else None
            encoder = stack.enter_context(_pipe(_encode_args(source, temp, video, timing, timing.start - origin),
                                                stdin=subprocess.PIPE))
            shape = (height, width, 3)
            source_frames = (_read_frame(frames, shape) for _ in range(count))
            if plates is not None:
                def composite(frame):
                    result = frame.copy()
                    np.copyto(result, _read_frame(plates, shape), where=selected[:, :, None])
                    return result

                output_frames = map(composite, source_frames)
            else:
                prepared = map(matte.preprocess, source_frames) if matte is not None else source_frames
                if repair is None:
                    output_frames = prepared
                elif model is None:
                    output_frames = repair.sequence(prepared)
                else:
                    output_frames = map(repair.apply, prepared)
            if timing.rate:
                for result in output_frames:
                    encoder.stdin.write(np.ascontiguousarray(result).data)
            else:
                with _timestamped_pipe(encoder.stdin, width, height, timing) as write:
                    for index, result in enumerate(output_frames):
                        write(result, index)
            if frames.read(1) or (plates is not None and plates.read(1)):
                raise RuntimeError("Decoded frame count differs from the container's timestamps.")
        if os.name == "nt":
            os.rename(temp, output)  # Windows rename refuses an existing destination.
        else:
            try:
                os.link(temp, output)
            except OSError as error:
                if error.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                    raise OSError("This destination cannot publish files using hard links. "
                                  "Export to a local disk with hard-link support.") from error
                raise
