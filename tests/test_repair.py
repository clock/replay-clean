"""Compare motion-assisted repair with a spatial fill on a known camera pan."""

import unittest

import cv2
import numpy as np

from replay_clean.repair import TemporalRepair


class MotionTest(unittest.TestCase):
    def test_pan_recovers_texture_under_fixed_overlay(self):
        rng = np.random.default_rng(54)
        noise = rng.integers(0, 256, size=(52, 140), dtype=np.uint8)
        wall = cv2.cvtColor(cv2.resize(noise, (280, 104)), cv2.COLOR_GRAY2BGR)
        mask = np.zeros((96, 160), dtype=np.uint8)
        mask[43:53, 80:92] = 255
        selected = mask != 0
        repair = TemporalRepair(mask)
        motion_errors = []
        spatial_errors = []

        for frame_index in range(18):
            x = 3 * frame_index
            expected = wall[:96, x:x + 160]
            recording = expected.copy()
            recording[selected] = (220, 15, 220)
            result = repair.apply(recording)
            np.testing.assert_array_equal(result[~selected], expected[~selected])
            if frame_index >= 7:
                spatial = cv2.inpaint(recording, mask, 3, cv2.INPAINT_TELEA)
                target = expected[selected].astype(np.int16)
                motion_errors.append(np.abs(target - result[selected]).mean())
                spatial_errors.append(np.abs(target - spatial[selected]).mean())

        self.assertLess(np.mean(motion_errors), 0.5 * np.mean(spatial_errors))

    def test_lookahead_recovers_start_and_end_of_pan(self):
        rng = np.random.default_rng(19)
        noise = rng.integers(0, 256, (72, 240, 3), dtype=np.uint8)
        texture = cv2.GaussianBlur(noise, (3, 3), 0.8)
        mask = np.zeros((72, 140), np.uint8)
        mask[26:48, 60:80] = 255
        truth = [texture[:, i*3:i*3+140] for i in range(24)]
        recordings = [frame.copy() for frame in truth]
        for frame in recordings:
            frame[mask != 0] = (12, 220, 180)
        result = list(TemporalRepair(mask).sequence(iter(recordings)))
        self.assertEqual(len(result), len(truth))
        for i in (0, len(truth)-1):
            np.testing.assert_array_equal(result[i][mask == 0], truth[i][mask == 0])
            error = np.abs(result[i][mask != 0].astype(float) - truth[i][mask != 0]).mean()
            baseline = cv2.inpaint(recordings[i], mask, 3, cv2.INPAINT_TELEA)
            spatial = np.abs(baseline[mask != 0].astype(float) - truth[i][mask != 0]).mean()
            self.assertLess(error, spatial * .4)

    def test_cut_with_same_texture_and_changed_color(self):
        rng = np.random.default_rng(23)
        texture = rng.integers(0, 110, (80, 200), dtype=np.uint8)
        mask = np.zeros((80, 120), np.uint8)
        mask[30:45, 54:66] = 255
        frames = []
        for i in range(16):
            gray = texture[:, 3*i:3*i+120]
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            frame[:, :, int(i >= 8)] += 110
            frame[mask != 0] = (0, 0, 0)
            frames.append(frame)
        restored = list(TemporalRepair(mask).sequence(frames))
        for i, frame in enumerate(restored):
            good = int(i >= 8)
            margin = frame[mask != 0, good].astype(float) - frame[mask != 0, 1-good]
            self.assertGreater(margin.mean(), 95)

    def test_occluded_floor_seam_in_a_stationary_frame(self):
        mask = np.zeros((140, 220), np.uint8)
        mask[45:100, 85:145] = 255
        scene = np.full((140, 220, 3), 170, np.uint8)
        cv2.line(scene, (0, 120), (219, 25), (24, 24, 24), 4, cv2.LINE_AA)
        recording = scene.copy()
        recording[mask != 0] = 230
        fixed = TemporalRepair(mask).apply(recording)
        error = np.abs(fixed[mask != 0].astype(float) - scene[mask != 0]).mean()
        self.assertLess(error, 6)

    def test_high_fps_pan_finds_visible_texture_farther_ahead(self):
        rng = np.random.default_rng(254)
        texture = cv2.GaussianBlur(rng.integers(0, 255, (64, 220, 3), np.uint8), (3, 3), .8)
        mask = np.zeros((64, 140), np.uint8)
        mask[22:43, 60:80] = 255
        selected = mask > 0

        def captured():
            for i in range(102):
                shift = i // 4
                frame = texture[:, shift:shift+140].copy()
                frame[selected] = 255
                yield frame

        repaired = next(TemporalRepair(mask, fps=240).sequence(captured()))
        truth = texture[:, :140]
        error = np.abs(repaired[selected].astype(float) - truth[selected]).mean()
        self.assertLess(error, 12)
        np.testing.assert_array_equal(repaired[~selected], truth[~selected])

    def test_wide_bar_uses_visible_ends_of_a_diagonal_line(self):
        height, width = 240, 1800
        scene = np.full((height, width, 3), 162, np.uint8)
        cv2.line(scene, (0, 225), (1799, 20), (20, 20, 20), 7, cv2.LINE_AA)
        mask = np.zeros((height, width), np.uint8)
        mask[110:139, 120:1680] = 255
        recording = scene.copy()
        recording[mask > 0] = (230, 40, 200)
        restored = TemporalRepair(mask, fps=48).apply(recording)
        line = (mask > 0) & (scene[:, :, 0] < 50)
        self.assertGreater(line.sum(), 1000)
        self.assertLess(np.abs(restored[line].astype(float) - scene[line]).mean(), 45)
        np.testing.assert_array_equal(restored[mask == 0], scene[mask == 0])

    def test_small_odd_canvas(self):
        frame = np.full((7, 11, 3), (31, 76, 87), np.uint8)
        mask = np.zeros((7, 11), np.uint8)
        mask[2:4, 3:5] = 255
        damaged = frame.copy()
        damaged[mask > 0] = 255
        restored = list(TemporalRepair(mask, fps=1).sequence([damaged] * 3))
        self.assertEqual(len(restored), 3)
        for result in restored:
            np.testing.assert_array_equal(result, frame)
