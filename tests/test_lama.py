"""Run the optional inference smoke test with REPLAY_CLEAN_LAMA_MODEL set."""

import os
import unittest
from pathlib import Path

import numpy as np

from replay_clean.lama import LamaRepair


@unittest.skipUnless(os.environ.get("REPLAY_CLEAN_LAMA_MODEL"), "local LaMa model not supplied")
class LamaTest(unittest.TestCase):
    def test_repairs_occlusion_on_a_known_color_field(self):
        mask = np.zeros((120, 460), dtype=np.uint8)
        mask[90:105, 45:390] = 255
        clean = np.full((120, 460, 3), [110, 220, 30], dtype=np.uint8)
        recording = clean.copy()
        selected = mask != 0
        recording[selected] = [255, 0, 255]

        model = Path(os.environ["REPLAY_CLEAN_LAMA_MODEL"])
        result = LamaRepair(mask, model).apply(recording)
        np.testing.assert_array_equal(result[~selected], clean[~selected])
        # Also checks RGB channel ordering and the model's output scaling.
        error = np.abs(result[selected].astype(np.int16) - clean[selected]).mean()
        self.assertLess(error, 25)
