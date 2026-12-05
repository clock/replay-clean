"""Exercise real demuxing, pixel repair and export using tiny, generated videos."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from unittest import mock
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from replay_clean.cli import main
from replay_clean.engine import clean, frame_at, probe_size


WIDTH, HEIGHT = 160, 96
RATE = Fraction(24000, 1001)
FRAME_COUNT = 17
OVERLAY = np.s_[32:56, 64:96]
INTERIOR = np.s_[:, 36:52, 68:92]
HUD = np.s_[:, 8:16, 8:24]


def write_video(path, frames, *, audio=False):
    command = [
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(RATE), "-i", "pipe:0",
    ]
    if audio:
        duration = float(len(frames) / RATE)
        command += [
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-c:a", "aac",
        ]
    command += ["-c:v", "ffv1", str(path)]
    subprocess.run(command, input=frames.tobytes(), check=True)


def streams(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)
    ])
    return json.loads(result)["streams"]


def decode_video(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def decode_audio(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<f4")


def mean_error(got, expected):
    return np.abs(got.astype(np.int16) - expected.astype(np.int16)).mean()


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tempdir.cleanup)
        cls.directory = Path(cls.tempdir.name)
        cls.source = cls.directory / "recording.mkv"
        cls.plate = cls.directory / "plate.mkv"
        cls.mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        cls.mask[OVERLAY] = 255

        cls.truth = np.empty((FRAME_COUNT, HEIGHT, WIDTH, 3), dtype=np.uint8)
        for i, frame in enumerate(cls.truth):
            frame[:] = 70 + i * 4
            # A moving feature, fully occluded in the input, checks plate sync.
            x = 64 + (i * 7) % 24
            frame[32:56, x:x + 8] = 20
            frame[4:20, 4:28] = 210

        recording = cls.truth.copy()
        for frame in recording:
            frame[OVERLAY] = (220, 15, 220)
        write_video(cls.source, recording, audio=True)
        plate_frames = cls.truth.copy()
        plate_frames[:, 4:20, 4:28] = 0  # Clean capture has its entire HUD hidden.
        write_video(cls.plate, plate_frames)

    def test_plate_reconstructs_occluded_motion_and_retains_hud_and_audio(self):
        output = self.directory / "paired.mp4"
        clean(self.source, output, self.mask, plate=self.plate)
        tracks = streams(output)
        video = next(track for track in tracks if track["codec_type"] == "video")
        self.assertEqual((video["width"], video["height"]), (WIDTH, HEIGHT))
        self.assertEqual(Fraction(video["avg_frame_rate"]), RATE)
        result = decode_video(output)
        self.assertEqual(result.shape, self.truth.shape)
        self.assertLess(mean_error(result[INTERIOR], self.truth[INTERIOR]), 6)
        self.assertLess(mean_error(result[HUD], self.truth[HUD]), 6)

        audio = decode_audio(output)
        original = decode_audio(self.source)
        # MP4-compatible source audio is copied through without generational loss.
        def packet_hashes(path):
            return subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                "packet=data_hash", "-show_data_hash", "sha256", "-of", "csv=p=0", str(path),
            ]).splitlines()
        self.assertEqual(packet_hashes(output), packet_hashes(self.source))
        # Container edits can change the padding by a packet.
        self.assertLess(abs(len(audio) - len(original)), 2400)
        frequencies = np.fft.rfftfreq(len(audio), d=1 / 48000)
        peak = frequencies[np.argmax(np.abs(np.fft.rfft(audio)))]
        self.assertAlmostEqual(peak, 440, delta=3)
        self.assertGreater(np.sqrt(np.mean(audio ** 2)), 0.04)

    def test_single_capture_fills_mask_and_preserves_adjacent_detail(self):
        output = self.directory / "single.mp4"
        clean(self.source, output, self.mask)
        result = decode_video(output)
        self.assertEqual(result.shape, self.truth.shape)
        for i, frame in enumerate(result):
            fill = frame[36:52, 68:92]
            self.assertLess(mean_error(fill, np.full_like(fill, 70 + i * 4)), 14)
        self.assertLess(mean_error(result[HUD], self.truth[HUD]), 6)

    def test_cli_preview_scales_rect_to_video_size(self):
        config = self.directory / "scaled-mask.json"
        config.write_text(json.dumps({
            "reference_size": [80, 48],
            "regions": [{"label": "prompt", "rect": [32, 16, 16, 12]}],
        }), encoding="utf-8")
        output = self.directory / "preview.png"
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(["preview", str(self.source), str(output), "--mask", str(config)])
        self.assertEqual(status, 0)
        preview = cv2.imread(str(output))
        original = decode_video(self.source)[0]
        changed = np.any(preview != original, axis=2)
        np.testing.assert_array_equal(changed, self.mask != 0)

    def test_video_start_offset_survives_mux(self):
        delayed = self.directory / "delayed.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-itsoffset", "0.25", "-i", str(self.source),
            "-i", str(self.source), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(delayed),
        ], check=True)
        output = self.directory / "delayed.mp4"
        clean(delayed, output, self.mask)
        for path in (delayed, output):
            starts = {t["codec_type"]: float(t["start_time"]) for t in streams(path)}
            self.assertAlmostEqual(starts["video"] - starts["audio"], 0.25, delta=0.025)

    def test_irregular_timing_audio_and_plate_alignment(self):
        irregular = self.directory / "irregular.mkv"
        def omit_one_frame(destination, which):
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", str(self.source),
                "-vf", f"select='not(eq(n,{which}))'", "-fps_mode", "vfr", "-c:v", "ffv1",
                "-c:a", "copy", str(destination),
            ], check=True)

        omit_one_frame(irregular, 5)
        output = self.directory / "irregular.mp4"
        clean(irregular, output, self.mask, plate=irregular)
        def times(path):
            data = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "packet=pts_time", "-of", "csv=p=0", str(path),
            ], text=True)
            return sorted(Fraction(line) for line in data.splitlines() if line)

        expected, actual = times(irregular), times(output)
        self.assertEqual(len(expected), FRAME_COUNT - 1)
        self.assertEqual([t - actual[0] for t in actual], [t - expected[0] for t in expected])
        self.assertEqual(decode_audio(output).size // 4800, decode_audio(irregular).size // 4800)
        self.assertLess(mean_error(decode_video(output)[5], decode_video(irregular)[5]), 6)
        shifted = self.directory / "other-cadence.mkv"
        omit_one_frame(shifted, 4)
        failed = self.directory / "mismatched.mp4"
        with self.assertRaisesRegex(ValueError, "timestamps"):
            clean(irregular, failed, self.mask, plate=shifted)
        self.assertFalse(failed.exists())

    def test_odd_dimensions_and_long_final_hold(self):
        import av

        # VFR with deliberately irregular presentation and a terminal hold
        # unrelated to the gap before it. Lossless input keeps colors verifiable.
        source = self.directory / "final-hold.mp4"
        output = self.directory / "odd-export.mp4"
        pts = [0, 41, 160, 171, 244]
        durations = [41, 119, 11, 73, 320]
        with av.open(str(source), "w", options={"video_track_timescale": "1000"}) as container:
            stream = container.add_stream("libx264", rate=24)
            stream.width, stream.height = 127, 95
            stream.pix_fmt = "yuv444p"
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
            stream.options = {"bf": "0", "crf": "0"}
            def mux(packets):
                for packet in packets:
                    packet.duration = durations[pts.index(packet.pts)]
                    container.mux(packet)
            for i, stamp in enumerate(pts):
                pixels = np.full((95, 127, 3), i * 30, np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                frame.pts = stamp
                frame.time_base = Fraction(1, 1000)
                mux(stream.encode(frame))
            mux(stream.encode(None))
        mask = np.zeros((95, 127), np.uint8)
        mask[25:30, 28:32] = 255
        clean(source, output, mask)
        self.assertEqual(probe_size(output), (127, 95))
        with av.open(str(output)) as container:
            stream = container.streams.video[0]
            self.assertEqual(stream.format.name, "yuv444p")
            packets = [pkt for pkt in container.demux(stream) if pkt.pts is not None]
            self.assertEqual([pkt.pts * pkt.time_base * 1000 for pkt in packets], pts)
            self.assertEqual(packets[-1].duration * packets[-1].time_base * 1000, durations[-1])

    def test_hdr_preview_and_export_retain_highlights_and_tag_sdr(self):
        installed = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]).split()
        if not {b"zscale", b"tonemap"} <= set(installed):
            self.skipTest("HDR tests require FFmpeg with zscale and tonemap")
        mask = np.zeros((95, 127), np.uint8)
        mask[8:16, 5:17] = 255
        previews = []
        for transfer in ("smpte2084", "arib-std-b67"):
            with self.subTest(transfer=transfer):
                source = self.directory / f"{transfer}.mkv"
                output = self.directory / f"{transfer}-sdr.mp4"
                ramp = ("nullsrc=s=127x95:r=24,format=yuv444p10le,"
                        "geq=lum='64+875*X/W':cb=512:cr='if(gt(Y,70),600,512)',"
                        f"setparams=range=limited:color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", ramp, "-frames:v", "4", "-c:v", "ffv1",
                    "-color_primaries", "bt2020", "-color_trc", transfer, "-colorspace", "bt2020nc", str(source),
                ], check=True)
                frame = frame_at(source, 0)
                previews.append(frame)
                profile = frame[45, [0, 32, 64, 96, 112, 123], 1].astype(int)
                self.assertLess(profile[0], 4)
                self.assertTrue(np.all(np.diff(profile) >= 3), profile)
                self.assertGreater(profile[-1], 225)
                blue, green, red = map(int, frame[80, 64])
                self.assertGreater(red, max(blue, green) + 20)
                clean(source, output, mask)
                video = streams(output)[0]
                self.assertEqual(tuple(video[k] for k in ("color_transfer", "color_primaries", "color_space")),
                                 ("bt709", "bt709", "bt709"))
                self.assertEqual((video["width"], video["height"], video["nb_frames"]), (127, 95, "4"))
                self.assertEqual(Fraction(video["avg_frame_rate"]), Fraction(24))
                self.assertLess(mean_error(frame_at(output, 0)[mask == 0], frame[mask == 0]), 3)
        # The same code values describe different luminance under PQ and HLG.
        self.assertGreater(mean_error(*previews), 5)

    def test_missing_tonemap_filter_reports_hdr_dependency(self):
        from replay_clean.engine import _decode_args
        with mock.patch("replay_clean.engine._run", return_value=b"zscale"):
            with self.assertRaisesRegex(RuntimeError, "zscale and tonemap"):
                _decode_args(self.source, {"color_transfer": "smpte2084"})

    def test_rotated_capture_uses_upright_masks_and_arbitrary_rate(self):
        base = self.directory / "landscape.mp4"
        rotated = self.directory / "display-rotation.mp4"
        output = self.directory / "upright.mp4"
        rate = Fraction(123, 7)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(self.source), "-an", "-vf", f"fps={rate}",
            "-c:v", "libx264", str(base),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(base), "-c", "copy",
            "-metadata:s:v:0", "rotate=90", str(rotated),
        ], check=True)
        # FFmpeg 6+ moved rotation from metadata to display side data.
        if probe_size(rotated) == (WIDTH, HEIGHT):
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(base),
                "-c", "copy", str(rotated),
            ], check=True)
        self.assertEqual(probe_size(rotated), (HEIGHT, WIDTH))
        preview = frame_at(rotated, 0)
        self.assertLess(mean_error(preview, np.rot90(frame_at(base, 0))), 1)
        upright_mask = np.ascontiguousarray(np.rot90(self.mask))
        clean(rotated, output, upright_mask)
        self.assertEqual(probe_size(output), (HEIGHT, WIDTH))
        self.assertEqual(Fraction(streams(output)[0]["avg_frame_rate"]), rate)
        self.assertLess(mean_error(frame_at(output, 0)[upright_mask == 0],
                                   preview[upright_mask == 0]), 5)

    def test_mask_with_wrong_dimensions_fails_without_output(self):
        output = self.directory / "bad-mask.mp4"
        with self.assertRaises((ValueError, RuntimeError)):
            clean(self.source, output, self.mask[:-1])
        self.assertFalse(output.exists())

    def test_short_plate_fails_without_partial_output(self):
        short_plate = self.directory / "short.mkv"
        write_video(short_plate, self.truth[:6])
        output = self.directory / "bad-plate.mp4"
        with self.assertRaises((ValueError, RuntimeError)):
            clean(self.source, output, self.mask, plate=short_plate)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
