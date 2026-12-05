"""Reconstruct small fixed overlays from nearby visible scenery when motion agrees."""

from collections import deque

import cv2
import numpy as np


class TemporalRepair:
    def __init__(self, mask):
        self.mask = (mask != 0).astype(np.uint8) * 255
        self.history = deque(maxlen=7)
        height, width = mask.shape
        self.windows = []
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            margin = max(32, min(96, max(w, h) // 2))
            window = np.s_[max(0, y-margin):min(height, y+h+margin),
                           max(0, x-margin):min(width, x+w+margin)]
            region = self.mask[window]
            # Flow patches straddling UI edges lock onto the stationary text.
            context = cv2.erode(255 - region, np.ones((15, 15), np.uint8))
            self.windows.append((window, context))

    @staticmethod
    def _recover(now, current, past, gray, mask, context, remaining, output):
        corners = cv2.goodFeaturesToTrack(now, 100, 0.012, 5, mask=context)
        if corners is None or len(corners) < 8:
            return
        tracked, status, errors = cv2.calcOpticalFlowPyrLK(
            now, gray, corners, None, winSize=(15, 15), maxLevel=3
        )
        xy = np.rint(tracked[:, 0]).astype(int)
        h, w = now.shape
        valid = ((status.ravel() == 1) & (errors.ravel() < 15)
                 & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h))
        valid &= context[xy[:, 1].clip(0, h-1), xy[:, 0].clip(0, w-1)] > 0
        if valid.sum() < 8:
            return
        transform, inliers = cv2.estimateAffinePartial2D(
            corners[valid], tracked[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if transform is None or inliers.sum() < max(8, valid.sum() * 0.72):
            return
        scale = np.hypot(*transform[0, :2])
        if not 0.93 < scale < 1.07:
            return
        # Warp previous source pixels, never previously synthesized output.
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        safe = cv2.warpAffine(255 - mask, transform, (w, h), flags=flags) == 255
        take = remaining & safe
        if not take.any():
            return
        aligned = cv2.warpAffine(past, transform, (w, h), flags=flags)
        check = safe & (context > 0)
        if check.sum() < 64:
            return
        # Reject cuts, parallax and effects that disagree with the local motion.
        error = cv2.absdiff(aligned, current)
        if np.mean(np.max(error[check], axis=1) < 24) < 0.78:
            return
        output[take] = aligned[take]
        remaining[take] = False

    def apply(self, frame):
        result = frame.copy()
        samples = []
        for index, (window, context) in enumerate(self.windows):
            # Store only windows around the overlays.
            local = frame[window].copy()
            gray = cv2.cvtColor(local, cv2.COLOR_BGR2GRAY)
            samples.append((local, gray))
            mask = self.mask[window]
            remaining = mask != 0
            view = result[window]
            for age in (1, 3, 7):
                if len(self.history) >= age and remaining.any():
                    past, old_gray = self.history[-age][index]
                    self._recover(gray, local, past, old_gray, mask, context, remaining, view)
            if remaining.any():
                filled = cv2.inpaint(view, remaining.astype(np.uint8), 3, cv2.INPAINT_TELEA)
                view[remaining] = filled[remaining]
        self.history.append(samples)
        return result
