"""Undo measured translucent replay layers before repairing their opaque details."""

import json
from pathlib import Path

import cv2
import numpy as np

from .layout import load_regions


def _calibration(name, contours):
    # The profiles are measured in sRGB video values at 1080p. Keep luma and
    # chroma transmission separate for the dark panel (4:2:0 capture).
    if name == "lotus-chat":
        w, h = 452, 39
        coverage = np.zeros((h, w), np.float32)
        coverage[4:36, 4:448] = 1.0
        coverage = cv2.GaussianBlur(coverage, (3, 3), .48)
        luma_gain = 1 - .38 * coverage
        chroma_gain = 1 - .28 * coverage
        offset = np.zeros_like(coverage)
        polygons = contours["chat"]
    elif name == "lotus-prompt":
        w, h = 274, 94
        y, x = np.mgrid[:h, :w].astype(np.float32)
        # Horizontal opacity ramp across the full prompt backplate. Rounded
        # vertical coverage accounts for antialiasing at its top/bottom edge.
        ramp = np.interp(x, [10, 32, 65, 102, 137, 157, 179, 207, 236, 265],
                         [0, .015, .055, .095, .123, .13, .127, .105, .060, 0])
        band = np.interp(y, [1, 2, 3, 4, 87, 88, 89, 90], [0, .15, .83, 1, 1, .82, .25, 0])
        alpha = (ramp * band).astype(np.float32)
        distance = np.abs(x - 40.7) + np.abs(y - 45.7)
        diamond = .22 * np.clip(38.0 - distance, 0, 1)
        # Composite a neutral translucent diamond over the lighter backplate.
        luma_gain = (1 - alpha) * (1 - diamond)
        chroma_gain = luma_gain
        offset = 227 * alpha * (1 - diamond) + 166 * diamond
        polygons = contours["prompt"]
    else:
        raise ValueError(f"Unknown overlay matte: {name}")

    holes = np.zeros((h, w), np.uint8)
    for polygon in polygons:
        cv2.fillPoly(holes, [np.array(polygon, np.int32)], 255)
    if name == "lotus-chat":
        # The sharp edge in the source leaves alternating chroma fringes in
        # 4:2:0 recordings. Repair the narrow rim from its restored neighbours.
        cv2.rectangle(holes, (4, 4), (447, 35), 255, 3)
        holes = cv2.dilate(holes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if name == "lotus-prompt":
        # Font shadows and chroma bleed extend beyond the bright glyphs.
        holes = cv2.dilate(holes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        # The keycap and hairline diamond border are too opaque for stable
        # inversion. The translucent interior retains usable scene detail.
        holes[(distance > 32) & (distance < 43)] = 255
        holes[27:65, 22:60] = 255
        holes[1:5, 36:251] = holes[87:91, 36:251] = 255
    return luma_gain, chroma_gain, offset, holes


def _project_layer(layer, region):
    """Resample only the visible part, keeping the control's uncropped coordinates."""
    x, y, w, h = region.rect
    left, top, width, height = region.visible
    if w * h <= 4 * max(layer.size, width * height):
        resized = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA)
        return resized[top-y:top-y+height, left-x:left-x+width]
    # Reduce the calibration first to retain thin strokes when downsampling.
    # Coordinates for an oversized cropped viewport never allocate offscreen pixels.
    reduced = cv2.resize(layer, (min(w, layer.shape[1]), min(h, layer.shape[0])),
                         interpolation=cv2.INTER_AREA)
    xs = (np.arange(width, dtype=np.float64) + (left - x) + .5) * reduced.shape[1] / w - .5
    ys = (np.arange(height, dtype=np.float64) + (top - y) + .5) * reduced.shape[0] / h - .5
    xx, yy = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    return cv2.remap(reduced, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class OverlayMatte:
    def __init__(self, mask, layers):
        self.mask = mask
        self.layers = layers

    @classmethod
    def from_preset(cls, path, size, mask, layout="auto", viewport=None):
        return cls.from_regions(load_regions(path, size, layout, viewport), size, mask)

    @classmethod
    def from_regions(cls, regions, size, mask):
        if not any(region.matte for region in regions):
            return cls(mask, [])
        contours = json.loads(Path(__file__).with_name("mattes.json").read_text(encoding="utf-8"))
        width, height = size
        residual = np.zeros_like(mask)
        layers = []
        for region in regions:
            x1, y1, w, h = region.visible
            x2, y2 = x1 + w, y1 + h
            roi = np.s_[y1:y2, x1:x2]
            if region.matte is None:
                residual[roi] = 255
                continue
            gain, chroma, offset, holes = _calibration(region.matte, contours)
            if region.matte == "lotus-prompt":
                # The source reference for this calibration is 274 × 94.
                known = np.float32(holes == 0)
                known[:, :83] = 0
                known[28:62, 89:260] = 0
            else:
                known = np.float32((gain > .998) & (holes == 0))
            gain, chroma, offset, holes, known = (
                _project_layer(a, region) for a in (gain, chroma, offset, holes, known)
            )
            holes = holes > 0
            residual[roi][holes] = 255
            shape = (w, h)
            margin = max(6, round(width / 90))
            outer = np.s_[max(0, y1 - margin):min(height, y2 + margin),
                          max(0, x1 - margin):min(width, x2 + margin)]
            top, left = y1 - outer[0].start, x1 - outer[1].start
            inner = np.s_[top:top + shape[1], left:left + shape[0]]
            trusted = np.ones((outer[0].stop - outer[0].start, outer[1].stop - outer[1].start), np.float32)
            trusted[inner] = known
            layers.append((roi, (1 / gain)[:, :, None], (1 / chroma)[:, :, None], offset[:, :, None],
                           outer, inner, trusted, (gain < .999) | holes))
        return cls(residual, layers)

    def preprocess(self, frame):
        if not self.layers:
            return frame
        result = frame.copy()
        for roi, inverse_luma, inverse_chroma, offset, outer, inner, trusted, affected in self.layers:
            image = result[roi].astype(np.float32)
            luma = (.0722 * image[:, :, 0] + .7152 * image[:, :, 1] + .2126 * image[:, :, 2])[:, :, None]
            restored = (luma - offset) * inverse_luma + (image - luma) * inverse_chroma
            patch = result[outer].astype(np.float32)
            patch[inner] = restored
            # Estimate background colour and texture from either side of the
            # overlay, at reduced scale. Only flat, colour-consistent pixels
            # accept the correction; keep high-contrast scene edges intact.
            rgba = np.dstack((trusted, patch * trusted[..., None], patch ** 2 * trusted[..., None]))
            thumb = cv2.resize(rgba, (max(1, patch.shape[1] // 4), max(1, patch.shape[0] // 4)),
                               interpolation=cv2.INTER_NEAREST)
            # OpenCV resizes tensors with >4 channels only with nearest/linear.
            stats = cv2.GaussianBlur(thumb, (0, 0), max(1.5, patch.shape[0] / 25))
            stats = cv2.resize(stats, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)[inner]
            denom = np.maximum(stats[:, :, :1], .0001)
            mean = stats[:, :, 1:4] / denom
            deviation = np.sqrt(np.maximum(stats[:, :, 4:] / denom - mean ** 2, 0)).max(axis=2)
            delta = mean - restored
            flat = np.clip((17 - deviation) / 11, 0, 1)
            plausible = np.clip((38 - np.max(np.abs(delta), axis=2)) / 18, 0, 1)
            corrected = restored + delta * (flat * plausible * affected)[:, :, None]
            result[roi] = np.rint(corrected).clip(0, 255).astype(np.uint8)
        return result
