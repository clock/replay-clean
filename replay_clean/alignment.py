"""Locate the fixed glyphs within a few pixels of a mapped replay preset."""

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _signatures():
    # Each pair marks the light and dark sides of one persistent glyph edge.
    return json.loads(Path(__file__).with_name("anchors.json").read_text(encoding="utf-8"))


def _search(region, size, signature):
    x, y, w, h = region.rect
    rw, rh = signature["size"]
    width, height = size
    if region.visible != region.rect or min(w / rw, h / rh) < .22:
        return None
    pad_x = max(2, round(12 * w / rw))
    pad_y = max(2, round(12 * h / rh))
    left, top = max(0, x - pad_x), max(0, y - pad_y)
    right, bottom = min(width, x + w + pad_x), min(height, y + h + pad_y)
    native = np.zeros((rh, rw), np.float32)
    for a, b, c, d in signature["pairs"]:
        # Below 720p the thin chat lettering can disappear in compression.
        # The larger input icon retains a measurable light/dark boundary.
        weight = .15 if region.matte == "lotus-chat" and w/rw < .7 and a < 80 else 1.
        native[b, a] += weight
        native[d, c] -= weight
    native = cv2.GaussianBlur(native, (3, 3), .65)
    stamp = cv2.resize(native, (w, h), interpolation=cv2.INTER_AREA if w < rw else cv2.INTER_LINEAR)
    stamp -= stamp.mean()
    mass = stamp[stamp > 0].sum()
    if mass < .01:
        return None
    return np.s_[top:bottom, left:right], stamp / mass, (x-left, y-top), (w/rw, h/rh)


def _offset(responses, origin, scale):
    if not responses:
        return 0, 0
    score = np.median(responses, axis=0)
    y, x = np.unravel_index(score.argmax(), score.shape)
    x0, y0 = origin
    peak = score[y, x]
    if (x, y) == origin or peak < 15 or peak - score[y0, x0] < max(4, peak*.065):
        return 0, 0
    # A credible registration peaks in the same neighborhood across frames.
    # Flat walls, different labels and moving scene edges give ambiguous peaks.
    radius_x, radius_y = (max(1, round(1.5*s)) for s in scale)
    outside = score.copy()
    outside[max(0, y-radius_y):y+radius_y+1, max(0, x-radius_x):x+radius_x+1] = -np.inf
    if peak - outside.max() < max(4, peak*.09):
        return 0, 0
    for response in responses:
        if response[y, x] < max(10, .85*response.max()):
            return 0, 0
    return int(x-x0), int(y-y0)


def _responses(search, frames):
    area, stamp, _, _ = search
    responses = []
    for frame in frames:
        gray = cv2.cvtColor(frame[area], cv2.COLOR_BGR2GRAY).astype(np.float32)
        responses.append(cv2.matchTemplate(gray, stamp, cv2.TM_CCORR))
    return responses


def _layout_evidence(search, frames):
    responses = _responses(search, frames)
    if not responses:
        return 0
    score = np.median(responses, axis=0)
    y, x = np.unravel_index(score.argmax(), score.shape)
    peak = float(score[y, x])
    if peak < 23 or any(r[y, x] < .85 * r.max() for r in responses):
        return 0
    _, _, origin, scale = search
    rx, ry = (max(1, round(1.5 * s)) for s in scale)
    outside = score.copy()
    outside[max(0,y-ry):y+ry+1, max(0,x-rx):x+rx+1] = -np.inf
    if peak - outside.max() < max(5, peak * .15):
        return 0
    # Penalize candidates which only fit after searching a substantial distance.
    shift = np.hypot((x - origin[0]) / scale[0], (y - origin[1]) / scale[1])
    return max(0., peak - shift)


def select_layout(candidates, size, frames):
    """Return a layout only when stable glyph evidence separates it from the others."""
    signatures = _signatures()
    samples = None
    rankings = []
    for regions in candidates:
        hits = []
        for region in regions:
            if region.matte not in signatures:
                continue
            search = _search(region, size, signatures[region.matte])
            if search is None:
                continue
            if samples is None:
                samples = list(frames)
            evidence = _layout_evidence(search, samples)
            if evidence:
                hits.append(evidence)
        rankings.append((sum(hits), hits, regions))
    if not rankings or not samples:
        return None
    rankings.sort(key=lambda entry: entry[0], reverse=True)
    score, hits, winner = rankings[0]
    runner = rankings[1][0] if len(rankings) > 1 else 0
    if not hits or score - runner < max(12., .2 * score):
        return None
    if len(hits) == 1 and (hits[0] < 36 or len(samples) < 2):
        return None
    return winner


def refine_regions(regions, size, frames):
    """Refine recognized control positions and leave user-drawn boxes in place."""
    signatures = _signatures()
    searches = {}
    for index, region in enumerate(regions):
        if region.matte in signatures:
            search = _search(region, size, signatures[region.matte])
            if search is not None:
                searches[index] = search
    if not searches:
        return regions
    samples = list(frames)
    result = list(regions)
    for i, search in searches.items():
        _, _, origin, scale = search
        dx, dy = _offset(_responses(search, samples), origin, scale)
        if dx or dy:
            x, y, w, h = regions[i].rect
            corrected = (x+dx, y+dy, w, h)
            result[i] = replace(regions[i], rect=corrected, visible=corrected)
    return result
