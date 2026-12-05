import unittest
from unittest.mock import patch

import cv2
import numpy as np

from replay_clean.alignment import refine_regions
from replay_clean.layout import MappedRegion


class AlignmentTests(unittest.TestCase):
    # Two blocks of strokes with different spacing give a unique position.
    signature = {
        "size": [100, 30],
        "pairs": [[x, y, x + 4, y] for x, y in
                  ((8, 6), (17, 16), (24, 9), (38, 21), (58, 13), (76, 20), (86, 8))]
    }

    def test_registration_survives_resizing_and_lossy_encoding(self):
        rect = (35, 21, 75, 23)
        region = MappedRegion(rect, rect, "example", "Example")
        frames = []
        for base in (48, 85, 121):
            glyph = np.full((30, 100), base, np.uint8)
            for x, y, a, b in self.signature["pairs"]:
                cv2.circle(glyph, (x, y), 2, 245, -1)
                cv2.circle(glyph, (a, b), 2, 10, -1)
            frame = np.full((80, 160), base, np.uint8)
            frame[19:42, 39:114] = cv2.resize(glyph, (75, 23), interpolation=cv2.INTER_AREA)
            _, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 35])
            frames.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
        with patch("replay_clean.alignment._signatures", return_value={"example": self.signature}):
            mapped, = refine_regions([region], (160, 80), frames)
        self.assertEqual(mapped.visible, (39, 19, 75, 23))
        self.assertEqual(mapped.rect, mapped.visible)

    def test_inconclusive_frame_keeps_user_position(self):
        rect = (35, 21, 100, 30)
        region = MappedRegion(rect, rect, "example", "Example")
        with patch("replay_clean.alignment._signatures", return_value={"example": self.signature}):
            result = refine_regions([region], (160, 80), [np.full((80, 160, 3), 93, np.uint8)])
        self.assertEqual(result, [region])

    def test_does_not_probe_custom_masks(self):
        def frames():
            raise AssertionError("No glyph localization needed")
            yield
        rect = (0, 0, 2, 2)
        region = MappedRegion(rect, rect, None, "Custom")
        self.assertEqual(refine_regions([region], (32, 32), frames()), [region])
