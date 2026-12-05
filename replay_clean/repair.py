"""Fill fixed overlays using visible pixels from both sides of a recorded moment."""

from collections import deque
from dataclasses import dataclass
from itertools import islice

import cv2
import numpy as np


@dataclass
class _Sample:
    image: np.ndarray
    gray: np.ndarray
    shot: int
    pose: np.ndarray


def _harmonic_fill(image, holes):
    # Carry observed boundary colors smoothly across the remaining gap.
    # Solve on successively finer grids so large holes converge quickly.
    if min(image.shape[:2]) < 12 or holes.sum() < 64:
        return cv2.inpaint(image, holes.astype(np.uint8), 3, cv2.INPAINT_NS)
    weight = (~holes).astype(np.float32)
    known = cv2.pyrDown(weight)
    small = cv2.pyrDown(image * weight[:, :, None]) / np.maximum(known[:, :, None], .001)
    prior = _harmonic_fill(np.rint(small).astype(np.uint8), known < .15)
    estimate = cv2.resize(prior.astype(np.float32), image.shape[1::-1],
                          interpolation=cv2.INTER_LINEAR)
    estimate[~holes] = image[~holes]
    for _ in range(7):
        smoothed = cv2.blur(estimate, (3, 3))
        np.copyto(estimate, smoothed, where=holes[:, :, None])
    return np.clip(np.rint(estimate), 0, 255).astype(np.uint8)


def _boundary_angles(gray, holes, span):
    """Estimate edge tangents immediately outside the damaged area.

    Short, compressed lines often disappear from the Hough detector. Pool
    gradients instead, giving the most weight to edges close to the hole.
    """
    distance = cv2.distanceTransform((~holes).astype(np.uint8), cv2.DIST_L2, 3)
    ring = (distance >= 3) & (distance <= np.clip(span / 2, 7, 32))
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)[ring]
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)[ring]
    bins = np.rint(np.degrees(np.arctan2(dy, dx)) + 90).astype(int) % 180
    magnitude = np.minimum(np.hypot(dx, dy), 150)
    votes = np.bincount(bins, weights=magnitude**2 / (distance[ring] + 4), minlength=180)
    peaks = sum(np.roll(votes, offset) for offset in range(-4, 5))
    for _ in range(2):
        peak = int(np.argmax(peaks))
        if peaks[peak] < 500:
            break
        offsets = np.arange(-4, 5)
        angle = peak + np.average(offsets, weights=votes[(peak + offsets) % 180])
        yield angle % 180
        peaks[(peak + np.arange(-10, 11)) % 180] = 0


def _structural_fill(image, holes):
    """Carry a straight surface boundary across a hole when both ends agree."""
    spatial = _harmonic_fill(image, holes)
    x, y, w, h = cv2.boundingRect(holes.astype(np.uint8))
    if min(w, h) < 5 or max(w, h) < 12:
        return spatial
    # Bound the rotated work arrays for wide bars and large captures. Pool
    # only visible samples so opaque overlay colors cannot leak into a prior.
    height, width = image.shape[:2]
    scale = 960 / np.hypot(width, height)
    if scale < .8:
        size = (max(1, round(width*scale)), max(1, round(height*scale)))
        known = (~holes).astype(np.float32)
        coverage = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
        pooled = cv2.resize(image * known[:, :, None], size, interpolation=cv2.INTER_AREA)
        reduced = np.rint(pooled / np.maximum(.001, coverage[:, :, None])).clip(0, 255).astype(np.uint8)
        estimate = _structural_fill(reduced, coverage < .99)
        expanded = cv2.resize(estimate, (width, height), interpolation=cv2.INTER_LINEAR)
        distance = cv2.distanceTransform(holes.astype(np.uint8), cv2.DIST_L2, 3)
        weight = np.minimum(1, distance[holes] * scale / 3)[:, None]
        spatial[holes] = np.rint(spatial[holes] + weight * (expanded[holes].astype(np.float32) - spatial[holes]))
        return spatial
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 22, 65)
    known = cv2.erode((~holes).astype(np.uint8), np.ones((5, 5), np.uint8))
    edges *= known
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 14, minLineLength=17, maxLineGap=4)
    if lines is None:
        lines = np.empty((0, 4), np.int32)
    center = np.array([x + w / 2, y + h / 2])
    candidates = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = np.hypot(x2 - x1, y2 - y1)
        middle = np.array([(x1+x2)/2, (y1+y2)/2])
        proximity = 1 + np.linalg.norm(middle-center) / max(w, h)
        angle = np.degrees(np.arctan2(y2-y1, x2-x1)) % 180
        candidates.append((length / proximity**2, angle))
    angles = []
    for _, angle in sorted(candidates, reverse=True):
        if all(min(abs(angle-a), 180-abs(angle-a)) > 5 for a in angles):
            angles.append(angle)
            if len(angles) == 3:
                break

    for angle in _boundary_angles(gray, holes, max(w, h)):
        if all(min(abs(angle-a), 180-abs(angle-a)) > 3 for a in angles):
            angles.append(angle)

    best_score = np.inf
    for angle in angles:
        # Rotate the estimated structure onto scan lines. For every missing
        # run interpolate between the nearest observed pixels at either end.
        rotation = cv2.getRotationMatrix2D((width/2, height/2), angle, 1)
        rw = int(np.ceil(abs(rotation[0,0])*width + abs(rotation[0,1])*height))
        rh = int(np.ceil(abs(rotation[0,1])*width + abs(rotation[0,0])*height))
        rotation[:,2] += [(rw-width)/2, (rh-height)/2]
        size = (rw, rh)
        observed = cv2.warpAffine(known * 255, rotation, size) == 255
        pixels = cv2.warpAffine(image, rotation, size)
        columns = np.arange(rw, dtype=np.int32)
        left = np.maximum.accumulate(np.where(observed, columns, -1), axis=1)
        right = np.minimum.accumulate(np.where(observed, columns, rw)[:, ::-1], axis=1)[:, ::-1]
        both = (left >= 0) & (right < rw)
        rows = np.arange(rh)[:, None]
        first = pixels[rows, left.clip(0, rw-1)].astype(np.float32)
        last = pixels[rows, right.clip(0, rw-1)].astype(np.float32)
        distance = np.maximum(1, right - left)
        mix = ((columns - left) / distance).astype(np.float32)
        interpolated = first + (last - first) * mix[:, :, None]
        difference = np.abs(last-first).max(axis=2)
        take = cv2.warpAffine(holes.astype(np.uint8), rotation, size) > 0
        support = both & take
        if not support.any():
            continue
        # Large endpoint discrepancies indicate an edge crossing the assumed
        # direction or separate surfaces, either of which can create streaks.
        coverage = support.sum() / max(1, take.sum())
        score = np.mean(np.minimum(60, difference[support])) + 50 * (1 - coverage)
        if score >= min(25, best_score):
            continue
        best_score = score
        trust = np.clip((48 - difference) / 34, 0, 1) * both
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        warped = cv2.warpAffine(interpolated, rotation, (width, height), flags=flags)
        strength = cv2.warpAffine(trust.astype(np.float32), rotation, (width, height), flags=flags)
        best = (warped, strength * np.clip((24-score)/13, 0, 1))
    if np.isfinite(best_score):
        warped, strength = best
        strength = strength[holes, None]
        spatial[holes] = np.clip(warped[holes]*strength + spatial[holes]*(1-strength), 0, 255)
    return spatial


class _Region:
    def __init__(self, selection, bounds, target):
        self.bounds = bounds
        self.target = target
        self.selection = selection
        # Reject compression ringing and LK patches that touch the stationary UI.
        self.safe = cv2.erode(255 - selection, np.ones((5, 5), np.uint8))
        self.context = cv2.erode(self.safe, np.ones((11, 11), np.uint8))
        radius = cv2.distanceTransform(target.astype(np.uint8), cv2.DIST_L2, 3).max()
        self.kernel = (2 * int(np.clip(radius + 12, 15, 90)) + 1,) * 2

    def sample(self, frame, previous):
        image = frame[self.bounds].copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if previous is None:
            return _Sample(image, gray, 0, np.eye(3))
        motion = self._track(previous.gray, gray)
        if motion is None:
            return _Sample(image, gray, previous.shot + 1, np.eye(3))
        return _Sample(image, gray, previous.shot, motion @ previous.pose)

    def _track(self, previous, current):
        corners = cv2.goodFeaturesToTrack(previous, 140, 0.006, 4, mask=self.context)
        if corners is None or len(corners) < 5:
            return None
        tracked, status, error = cv2.calcOpticalFlowPyrLK(
            previous, current, corners, None, winSize=(17, 17), maxLevel=3
        )
        x, y = np.rint(tracked[:, 0]).astype(int).T
        h, w = current.shape
        valid = ((status.ravel() > 0) & (error.ravel() < 18) &
                 (x >= 0) & (x < w) & (y >= 0) & (y < h))
        valid &= self.context[y.clip(0, h-1), x.clip(0, w-1)] != 0
        if valid.sum() < 5:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(
            corners[valid], tracked[valid], method=cv2.RANSAC, ransacReprojThreshold=1.4
        )
        if matrix is None or inliers.sum() < max(5, valid.sum() * .55):
            return None
        if not 0.92 < np.hypot(*matrix[0, :2]) < 1.09:
            return None
        return np.vstack((matrix, [0, 0, 1]))

    def fill(self, frame, current, donors):
        shape = current.gray.shape[::-1]
        best = np.full(current.gray.shape, np.inf, np.float32)
        result = frame[self.bounds]
        current_inverse = np.linalg.inv(current.pose)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        known = self.selection == 0
        for age, donor in donors:
            if donor.shot != current.shot:
                continue
            matrix = (donor.pose @ current_inverse)[:2]
            visible = cv2.warpAffine(self.safe, matrix, shape, flags=flags) == 255
            exposed = self.target & visible
            if not exposed.any():
                continue
            pixels = cv2.warpAffine(donor.image, matrix, shape, flags=flags)
            valid = visible & known
            # Score the actual alignment around each hole. This also checks
            # chained motion across faraway donors against the current image.
            err = cv2.absdiff(current.image, pixels).max(axis=2)
            evidence = cv2.boxFilter(valid.astype(np.float32), -1, self.kernel)
            residual = cv2.boxFilter((np.minimum(err, 72) * valid).astype(np.float32), -1, self.kernel)
            cost = residual / np.maximum(evidence, .001)
            score = cost + .065 * age
            take = exposed & (evidence > .16) & (cost < 6) & (score < best)
            np.copyto(result, pixels, where=take[:, :, None])
            best[take] = score[take]
        remaining = self.target & ~np.isfinite(best)
        if remaining.any():
            # Neighboring, unrelated overlays inside this patch must never
            # contribute their icon/text colors to the fallback.
            holes = remaining | ((self.selection != 0) & ~self.target)
            filled = _structural_fill(result, holes)
            result[remaining] = filled[remaining]


class TemporalRepair:
    # The nearest donors help quick pans. Wider baselines reveal more of
    # large panels during slow camera motion. Packet order is never changed.
    def __init__(self, mask, *, fps=60):
        # Always use the adjacent frame. Scale wider baselines by time so
        # 120/240 fps captures can reach pixels seen farther back in the pan.
        factor = np.clip(float(fps) / 60, .25, 4)
        self.ages = sorted({1, *(max(1, round(age * factor)) for age in (3, 6, 10, 16, 24, 36))})
        selection = (mask != 0).astype(np.uint8) * 255
        height, width = selection.shape
        self.regions = []
        # Text glyphs and adjacent keys share a motion estimate. Each masked
        # pixel belongs to a single group even if the context windows overlap.
        groups = cv2.dilate(selection, np.ones((15, 15), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
        for label in range(1, count):
            x, y, w, h = stats[label, :4]
            margin = max(45, min(128, max(w, h) // 2))
            bounds = np.s_[max(0, y-margin):min(height, y+h+margin),
                           max(0, x-margin):min(width, x+w+margin)]
            local = selection[bounds]
            target = (labels[bounds] == label) & (local != 0)
            self.regions.append(_Region(local.copy(), bounds, target))
        # BGR + gray are cached for each context crop. Future frames must
        # also retain their intact image for export. Budget each queue separately.
        patch_bytes = max(1, sum(region.selection.size * 4 for region in self.regions))
        self.history_limit = min(max(self.ages), max(1, (160 << 20) // patch_bytes))
        self.history = deque(maxlen=self.history_limit)
        frame_bytes = height * width * 3 + patch_bytes
        self.lookahead = min(max(1, round(24 * factor)), max(1, (160 << 20) // frame_bytes))

    def _sample(self, frame, previous):
        return [region.sample(frame, previous[i] if previous else None)
                for i, region in enumerate(self.regions)]

    def _render(self, frame, samples, history, future):
        result = frame.copy()
        for i, region in enumerate(self.regions):
            donors = []
            for age in self.ages:
                if age <= len(history):
                    donors.append((age, history[-age][i]))
                if age <= len(future):
                    donors.append((age, future[age-1][1][i]))
            region.fill(result, samples[i], donors)
        return result

    def apply(self, frame):
        """Repair one frame using earlier observations when streaming live."""
        samples = self._sample(frame, self.history[-1] if self.history else None)
        result = self._render(frame, samples, self.history, ())
        self.history.append(samples)
        return result

    def sequence(self, frames):
        """Repair a recorded clip with a bounded forward window, including its ends."""
        source = iter(frames)
        history = deque(maxlen=self.history_limit)
        future = deque()

        def append(frame):
            previous = future[-1][1] if future else (history[-1] if history else None)
            future.append((frame, self._sample(frame, previous)))

        for frame in islice(source, self.lookahead + 1):
            append(frame)
        while future:
            frame, samples = future.popleft()
            yield self._render(frame, samples, history, future)
            history.append(samples)
            following = next(source, None)
            if following is not None:
                append(following)
