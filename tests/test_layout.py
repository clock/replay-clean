import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from fractions import Fraction

import cv2
import numpy as np

from replay_clean.alignment import select_layout

from replay_clean.layout import load_regions, rasterize, resolve_viewport
from replay_clean.matte import OverlayMatte


class LayoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "mask.json"
        self.path.write_text(json.dumps({
            "reference_size": [160, 90],
            "regions": [{"label": "control", "rect": [40, 30, 20, 10]}],
        }))

    def test_same_shape_rounded_dimensions_and_stretch(self):
        self.assertEqual(resolve_viewport((1920,1080), (853,480)), (0,0,853,480))
        self.assertEqual(resolve_viewport((1920,1080), (853,481)), (0,0,853,481))
        self.assertEqual(resolve_viewport((1920,1080), (1440,1080), pixel_aspect=Fraction(4,3)),
                         (0,0,1440,1080))
        regions = load_regions(self.path, (200,200), "stretch")
        self.assertEqual(regions[0].visible, (50,66,25,23))

    def test_anamorphic_editor_mask_maps_display_pixels_back_to_source(self):
        # Chromium reports 427×240 for this 360×240 stream with 32:27 SAR.
        self.path.write_text(json.dumps({
            "reference_size": [427,240], "regions": [{"rect":[106,60,54,24]}],
        }))
        regions = load_regions(self.path, (360,240), pixel_aspect=Fraction(32,27))
        self.assertEqual(regions[0].visible, (89,60,46,24))
        # A different display aspect can coincidentally match the coded dimensions.
        with self.assertRaisesRegex(ValueError, "different shapes"):
            resolve_viewport((360,240),(360,240),pixel_aspect=Fraction(32,27))

    def test_automatic_bars_require_visible_picture_at_the_margins(self):
        for width,height in ((320,240), (400,180)):
            vp = resolve_viewport((160,90), (width,height), "fit")
            x,y,w,h = vp
            frame = np.full((height,width,3), 13, np.uint8)
            frame[y:y+h,x:x+w] = 120
            regions = load_regions(self.path, (width,height), frames=[frame])
            self.assertEqual(regions[0].visible, (x+80,y+60,40,20))
            for flat in (13,120):
                with self.assertRaisesRegex(ValueError, "different shapes"):
                    load_regions(self.path, (width,height), frames=[np.full_like(frame,flat)])

    def test_custom_viewport_and_center_crop(self):
        regions = load_regions(self.path, (320,240), viewport=(15,17,160,90))
        self.assertEqual(regions[0].visible, (55,47,20,10))
        regions = load_regions(self.path, (90,90), "cover")
        self.assertEqual(regions[0].visible, (5,30,20,10))

    def test_clipping_preserves_matte_coordinates_instead_of_squeezing(self):
        self.path.write_text(json.dumps({
            "reference_size": [452,39],
            "regions": [{"rect": [0,0,452,39], "matte": "lotus-chat"}],
        }))
        def mask_for(size, viewport):
            regions = load_regions(self.path, size, viewport=viewport)
            mask = rasterize(regions, size)
            return OverlayMatte.from_regions(regions,size,mask).mask

        full = mask_for((452,39),(0,0,452,39))
        cropped = mask_for((230,39),(-222,0,452,39))
        np.testing.assert_array_equal(full[:,222:], cropped)
        # The editor stores the visible rectangle and full matte geometry separately.
        self.path.write_text(json.dumps({
            "reference_size": [230,39],
            "regions": [{"rect": [0,0,230,39], "matte_rect": [-222,0,452,39], "matte":"lotus-chat"}],
        }))
        np.testing.assert_array_equal(cropped, mask_for((230,39),None))

    def test_fully_offscreen_controls_cannot_render_a_blank_mask(self):
        with self.assertRaisesRegex(ValueError, "outside the visible"):
            load_regions(self.path,(32,32),viewport=(-130,-50,160,90))

    def test_glyph_selects_distinct_layout_and_rejects_false_matches(self):
        self.path.write_text(json.dumps({
            "reference_size": [400,200],
            "regions": [{"rect":[280,145,100,30], "matte":"test-label"}],
        }))
        size = (400,400)
        candidates = [load_regions(self.path,size,mode) for mode in ("fit","stretch")]
        signature = {"size":[100,30], "pairs":[[i,j,i+4,j] for i,j in
                     ((8,6),(17,16),(24,9),(38,21),(58,13),(76,20),(86,8))]}
        frames = []
        for base in (40,90,130):
            frame = np.full((400,400,3),base,np.uint8)
            glyph = np.full((30,100,3),base,np.uint8)
            for x,y,a,b in signature["pairs"]:
                cv2.circle(glyph,(x,y),2,(245,245,245),-1)
                cv2.circle(glyph,(a,b),2,(10,10,10),-1)
            frame[290:350,280:380] = cv2.resize(glyph,(100,60))
            frames.append(frame)
        rng = np.random.default_rng(125)
        noise = [rng.integers(0,256,frames[0].shape,dtype=np.uint8) for _ in frames]
        with patch("replay_clean.alignment._signatures", return_value={"test-label":signature}):
            self.assertEqual(select_layout(candidates,size,frames),candidates[1])
            self.assertIsNone(select_layout(candidates,size,noise))
            self.assertIsNone(select_layout(candidates[1:]*2,size,frames))
