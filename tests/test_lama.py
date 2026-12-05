"""Run the optional inference smoke test with REPLAY_CLEAN_LAMA_MODEL set."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_held_capture_reuses_the_repair_and_keeps_changes_elsewhere(self):
        mask = np.zeros((200, 320), np.uint8)
        mask[40:51, 35:60] = 255
        frame = np.full((200, 320, 3), 80, np.uint8)
        frame[mask > 0] = 245
        repair = LamaRepair(mask, Path(os.environ["REPLAY_CLEAN_LAMA_MODEL"]))
        original = repair.apply(frame)
        held = frame.copy()
        held[-5:, -5:] = 210
        with patch.object(repair.session, "run", side_effect=AssertionError("Repeated inference")):
            output = repair.apply(held)
        np.testing.assert_array_equal(output[mask > 0], original[mask > 0])
        np.testing.assert_array_equal(output[mask == 0], held[mask == 0])


class PatchRepairTests(unittest.TestCase):
    def test_separated_controls_and_long_bar_keep_native_detail(self):
        from replay_clean.lama import _pack, _patches

        mask = np.zeros((1080, 1920), np.uint8)
        mask[700:748, 80:168] = 255
        mask[721:779, 455:1500] = 255
        mask[900:925, 1700:1810] = 255
        coverage = np.zeros(mask.shape, np.float32)
        for page in _pack(_patches(mask)):
            used = np.zeros((512, 512), bool)
            for patch, slot in page:
                self.assertEqual(patch.size, patch.original)
                self.assertFalse(used[slot].any())
                used[slot] = True
                coverage[patch.area] += patch.weight
        np.testing.assert_array_equal(coverage > 0, mask > 0)

    def test_temporal_blending_at_rest_and_after_cut(self):
        from replay_clean.lama import _History

        mask = np.zeros((80, 160), np.uint8)
        mask[32:48, 40:120] = 255
        region = mask > 0
        history = _History(np.s_[:, :], mask)
        first = np.full((80, 160, 3), 120, np.uint8)
        history.blend(first)
        second = first.copy()
        second[region] = 129
        repaired = history.blend(second)
        self.assertLess(repaired[region].mean(), 125)
        np.testing.assert_array_equal(repaired[~region], second[~region])
        cut = np.full_like(first, 200)
        np.testing.assert_array_equal(history.blend(cut), cut)
