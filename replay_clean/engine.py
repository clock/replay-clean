"""Stream SDR replay captures through a repair filter and encode a local MP4."""

import errno
import json
import math
import os
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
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
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,time_base,color_transfer,"
        "color_primaries,sample_aspect_ratio:stream_side_data=rotation:format=start_time",
        "-of", "json", _file(source),
    ]))
    if not info["streams"]:
        raise ValueError(f"No video stream in {source}")
    video = info["streams"][0]
    if any(item.get("rotation", 0) % 360 for item in video.get("side_data_list", [])):
        raise ValueError("Rotate the capture to its display orientation before cleaning it.")
    if video.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        raise ValueError("Convert HDR footage to SDR before cleaning it.")
    return video, Fraction(info["format"].get("start_time", "0"))


def probe_size(source: Path) -> tuple[int, int]:
    """Read the coded width and height of the first video stream."""
    video, _ = _metadata(source)
    return video["width"], video["height"]


def _decode_args(source):
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-threads", "2", "-filter_threads", "1", "-noautorotate",
        "-i", _file(source), "-map", "0:v:0",
    ]


def _raw_output():
    return ["-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]


def frame_at(source: Path, seconds: float) -> np.ndarray:
    """Read the first frame at or after the requested capture time (seconds)."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Preview time must be a finite, nonnegative number of seconds.")
    width, height = probe_size(source)
    cmd = _decode_args(source)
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


def _timing(source, video):
    # A nominal fps tag can exist on a VFR stream. Compare every presentation
    # timestamp against the CFR grid, allowing for a coarse container clock.
    with _pipe([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pts", "-of", "default=noprint_wrappers=1", _file(source),
    ], stdout=subprocess.PIPE) as proc:
        times = np.fromiter((int(line[4:]) for line in proc.stdout if line.startswith(b"pts=")), np.int64)
    if not times.size:
        raise ValueError(f"No timestamped video frames in {source}")
    times.sort()
    start = int(times[0]) * Fraction(video["time_base"])
    times -= times[0]
    period = Fraction(video["time_base"])
    if times.size > 1 and (np.diff(times) <= 0).any():
        raise ValueError("Duplicate video timestamps. Convert the capture to constant frame rate.")
    rates = [Fraction(video[key]) for key in ("r_frame_rate", "avg_frame_rate")
             if video.get(key) not in (None, "0/0")]
    # Some WebM muxers estimate NTSC rates from millisecond packet times.
    # Only accept a fallback rate if every frame fits its presentation grid.
    rates.extend(Fraction(n, 1001) for n in (24000, 30000, 60000, 120000))
    for rate in dict.fromkeys(rates):
        if rate <= 0:
            continue
        ticks_per_frame = 1 / (rate * period)
        expected = np.arange(times.size, dtype=np.float64) * float(ticks_per_frame)
        tolerance = 0.001 if ticks_per_frame.denominator == 1 else 1.001
        if np.max(np.abs(expected - times)) <= tolerance:
            return rate, start, times.size
    raise ValueError("Variable frame rate detected. Convert the capture to constant frame rate before cleaning.")


def _read_frame(stream, shape):
    size = math.prod(shape)
    raw = stream.read(size)
    if len(raw) != size:
        raise RuntimeError("Video ended before all expected frames could be decoded.")
    return np.frombuffer(raw, np.uint8).reshape(shape)


def _encode_args(source, temp, video, rate, offset):
    # Keep exact fractional cadence and any audio/video start offset. One tick
    # is at most a millisecond, including for integer-rate sources.
    clock = math.lcm(rate.numerator, 1000)
    ticks = round(offset * clock)
    sar = video.get("sample_aspect_ratio", "1:1").replace(":", "/")
    if sar in ("N/A", "0/1"):
        sar = "1/1"
    filters = f"scale=out_color_matrix=bt709,setsar={sar},settb=1/{clock},setpts=PTS+{ticks}"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-filter_threads", "1",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{video['width']}x{video['height']}",
        "-framerate", str(rate), "-i", "pipe:0", "-i", _file(source),
        "-map", "0:v:0", "-map", "1:a?", "-vf", filters, "-fps_mode", "passthrough",
        "-c:v", "libx264", "-threads:v", "4", "-preset", "veryfast", "-crf", "16",
        "-enc_time_base", f"1/{clock}", "-video_track_timescale", str(clock),
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
    ]
    for option, field in (("-color_trc", "color_transfer"), ("-color_primaries", "color_primaries")):
        if video.get(field) and video[field] != "unknown":
            cmd.extend([option, video[field]])
    return cmd + ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(temp)]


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
    if width % 2 or height % 2:
        raise ValueError("H.264 4:2:0 export requires an even frame width and height.")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != (height, width):
        raise ValueError(f"Expected a uint8 mask with shape ({height}, {width}).")
    selected = mask != 0
    if not np.any(selected):
        raise ValueError("The mask must select some pixels.")
    if plate is None and np.all(selected):
        raise ValueError("Single-capture repair needs unmasked scene pixels.")
    rate, start, count = _timing(source, video)
    if plate is not None:
        plate_video, _ = _metadata(plate)
        if (plate_video["width"], plate_video["height"]) != (width, height):
            raise ValueError("The clean plate must have the same dimensions as the source.")
        plate_rate, _, plate_count = _timing(plate, plate_video)
        if plate_rate != rate or plate_count != count:
            raise ValueError("The clean plate must have the same frame rate and frame count as the source.")

    residual = matte.mask if matte is not None and plate is None else mask
    repair = None
    if model is not None and residual.any():
        from .lama import LamaRepair
        repair = LamaRepair(residual, model)
    elif plate is None and residual.any():
        repair = TemporalRepair(residual)

    # A sibling temp file keeps writes local and publication atomic. link() also
    # prevents a concurrent export to the same destination from being overwritten.
    with tempfile.TemporaryDirectory(prefix=".replay-clean-", dir=output.parent) as temp_dir:
        temp = Path(temp_dir) / "encoded.mp4"
        with ExitStack() as stack:
            def decoder(path):
                return stack.enter_context(_pipe(_decode_args(path) + _raw_output(), stdout=subprocess.PIPE)).stdout

            frames = decoder(source)
            plates = decoder(plate) if plate is not None else None
            encoder = stack.enter_context(_pipe(_encode_args(source, temp, video, rate, start - origin), stdin=subprocess.PIPE))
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
            for result in output_frames:
                encoder.stdin.write(np.ascontiguousarray(result).data)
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
