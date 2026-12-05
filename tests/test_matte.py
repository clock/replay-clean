import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from replay_clean.cli import region_mask
from replay_clean.matte import OverlayMatte


PRESET = Path(__file__).resolve().parents[1] / "presets" / "lotus-prompt.json"


class OverlayMatteTest(unittest.TestCase):
    def test_dark_chat_field_restores_a_moving_coloured_edge(self):
        size = (1920, 1080)
        mask = region_mask(PRESET, size)
        matte = OverlayMatte.from_preset(PRESET, size, mask)
        for center in (150, 215):
            truth = np.full((1080, 1920, 3), (152, 194, 217), np.uint8)
            truth[:, center:center + 11] = (64, 110, 86)
            roi = np.s_[1029:1061, 26:470]
            # Model a translucent black replay field over known footage.
            bg = truth[roi].astype(np.float32)
            y = bg @ np.array([.0722, .7152, .2126], dtype=np.float32)
            capture = truth.copy()
            capture[roi] = np.rint(.62 * y[:, :, None] + .72 * (bg - y[:, :, None]))
            fixed = matte.preprocess(capture)
            band = np.s_[1038:1053, center-2:center+13]
            self.assertFalse(matte.mask[band].any())
            np.testing.assert_allclose(fixed[band], truth[band], atol=3)
            np.testing.assert_array_equal(fixed[mask == 0], capture[mask == 0])

    def test_opaque_holes_and_transparent_interiors_scale_with_the_clip(self):
        size = (960, 540)
        mask = region_mask(PRESET, size)
        matte = OverlayMatte.from_preset(PRESET, size, mask)
        self.assertGreater(matte.mask[438, 822], 0)  # T keycap
        self.assertGreater(matte.mask[415, 32], 0)   # portrait
        self.assertEqual(matte.mask[522, 128], 0)   # recoverable chat background
        self.assertLess(cv2.countNonZero(matte.mask), cv2.countNonZero(mask) * .65)

    def test_ordinary_mask_does_no_preprocessing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.json"
            path.write_text(json.dumps({"reference_size": [320, 240],
                                        "regions": [{"rect": [30, 40, 60, 20]}]}))
            mask = region_mask(path, (320, 240))
            matte = OverlayMatte.from_preset(path, (320, 240), mask)
            frame = np.zeros((240, 320, 3), np.uint8)
            self.assertIs(matte.preprocess(frame), frame)
            np.testing.assert_array_equal(matte.mask, mask)
