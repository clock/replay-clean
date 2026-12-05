"""Exercise real demuxing, pixel repair and export using tiny, generated videos."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from replay_clean.cli import main
from replay_clean.engine import clean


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
        # AAC encoding and container trims can change the padding by a packet.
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

    def test_irregular_timing_fails_without_silently_retiming_clip(self):
        irregular = self.directory / "irregular.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(self.plate),
            "-vf", "select='not(eq(n,5))'", "-fps_mode", "vfr", "-c:v", "ffv1", str(irregular),
        ], check=True)
        output = self.directory / "irregular.mp4"
        with self.assertRaisesRegex(ValueError, "frame rate"):
            clean(irregular, output, self.mask)
        self.assertFalse(output.exists())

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
