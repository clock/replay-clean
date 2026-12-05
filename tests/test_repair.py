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
