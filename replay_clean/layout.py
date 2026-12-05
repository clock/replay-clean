"""Map replay HUD regions from their reference canvas into decoded video pixels."""

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


class AmbiguousLayout(ValueError):
    """The reference and capture shapes differ without a verified viewport."""


class NoVisibleRegions(ValueError):
    """The inferred crop excludes every selected overlay."""


@dataclass(frozen=True)
class MappedRegion:
    rect: tuple[int, int, int, int]       # Complete control, including cropped pixels.
    visible: tuple[int, int, int, int]    # Portion available in the recording.
    matte: str | None
    label: str


def _intersect(rect, bounds):
    x, y, w, h = rect
    bx, by, bw, bh = bounds
    left, top = max(bx, x), max(by, y)
    right, bottom = min(bx + bw, x + w), min(by + bh, y + h)
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def _bars_match(frame, viewport):
    """Require dark margins and visible game content at both predicted boundaries."""
    x, y, w, h = viewport
    height, width = frame.shape[:2]
    # Treat letterboxes as pillarboxes in transposed coordinates.
    if w == width:
        frame = frame.swapaxes(0, 1)
        x, w, width = y, h, height
    if x < 2 or width - x - w < 2:
        return False
    band = max(2, min(16, w // 25))
    stride = max(1, frame.shape[0] // 160)
    for exterior, interior in ((frame[::stride, :x-1], frame[::stride, x+1:x+1+band]),
                               (frame[::stride, x+w+1:], frame[::stride, x+w-band-1:x+w-1])):
        if not interior.size or not exterior.size:
            return False
        if np.quantile(exterior, .99) > 24 or np.quantile(interior, .8) < 32:
            return False
    return True


def resolve_viewport(reference, size, layout="auto", viewport=None, frames=(), pixel_aspect=Fraction(1)):
    width, height = size
    rw, rh = reference
    if viewport is not None:
        if layout != "auto":
            raise ValueError("Choose either --viewport or --layout.")
        if len(viewport) != 4 or not all(type(n) is int for n in viewport) or min(viewport[2:]) < 1:
            raise ValueError("Viewport needs integer X,Y,W,H with positive width and height.")
        if not _intersect(viewport, (0, 0, width, height)):
            raise ValueError("The viewport is outside the video.")
        return tuple(viewport)
    full = (0, 0, width, height)
    # Fit in display space, then express the bounds in actual raster pixels.
    rw *= pixel_aspect.denominator
    rh *= pixel_aspect.numerator
    # Independent rounding or padding of both dimensions is common on exports.
    tolerance = min(2, min(width, height) / 100) * max(rw, rh)
    if layout == "stretch" or (layout == "auto" and abs(width * rh - height * rw) <= tolerance):
        return full
    if layout not in ("auto", "fit", "cover"):
        raise ValueError(f"Unknown layout: {layout}")
    use_width = (width * rh <= height * rw) == (layout != "cover")
    if use_width:
        w, h = width, max(1, (2 * width * rh + rw) // (2 * rw))
    else:
        w, h = max(1, (2 * height * rw + rh) // (2 * rh)), height
    fitted = ((width - w) // 2, (height - h) // 2, w, h)
    if layout == "auto" and not any(_bars_match(frame, fitted) for frame in frames):
        raise AmbiguousLayout("The mask and video have different shapes. For a centered game with bars use "
                         "--layout fit, for stretched footage use --layout stretch, or specify "
                         "--viewport X,Y,W,H. For a different in-game HUD layout use the editor.")
    return fitted


def load_regions(path, size, layout="auto", viewport=None, frames=(), pixel_aspect=Fraction(1)):
    with Path(path).open(encoding="utf-8") as stream:
        spec = json.load(stream)
    if not isinstance(spec, dict):
        raise ValueError("Expected a JSON mask object.")
    reference = spec.get("reference_size")
    if not isinstance(reference, list) or len(reference) != 2 or not all(
        type(n) is int and n > 0 for n in reference
    ):
        raise ValueError("reference_size must contain two positive integers.")
    regions = spec.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("Add at least one region to the mask.")
    rw, rh = reference
    vx, vy, vw, vh = resolve_viewport(reference, size, layout, viewport, frames, pixel_aspect)

    def transform(rect):
        x, y, w, h = rect
        left, top = x * vw // rw, y * vh // rh
        right, bottom = ((x + w) * vw + rw - 1) // rw, ((y + h) * vh + rh - 1) // rh
        return vx + left, vy + top, right - left, bottom - top

    mapped = []
    for index, region in enumerate(regions, 1):
        rect = region.get("rect") if isinstance(region, dict) else None
        if not isinstance(rect, list) or len(rect) != 4 or not all(type(n) is int for n in rect):
            raise ValueError(f"Region {index} needs four integer coordinates.")
        if _intersect(rect, (0, 0, rw, rh)) != tuple(rect):
            raise ValueError(f"Region {index} is empty or outside the reference frame.")
        matte = region.get("matte")
        if "matte" in region and (not isinstance(matte, str) or not matte):
            raise ValueError(f"Region {index} matte must be a nonempty identifier.")
        full = region.get("matte_rect", rect)
        if (not isinstance(full, list) or len(full) != 4 or not all(type(n) is int for n in full)
                or _intersect(rect, full) != tuple(rect)):
            raise ValueError(f"Region {index} matte_rect must contain its visible rectangle.")
        visible = _intersect(transform(rect), (0, 0, *size))
        if visible:
            mapped.append(MappedRegion(transform(full), visible, matte, str(region.get("label", ""))))
    if not mapped:
        raise NoVisibleRegions("All selected regions are outside the visible picture.")
    return mapped


def rasterize(regions, size):
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for region in regions:
        x, y, w, h = region.visible
        mask[y:y+h, x:x+w] = 255
    return mask
