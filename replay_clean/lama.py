"""Patch-based CPU inference for Carve's 512-pixel big-LaMa ONNX export."""

import math
import os
from pathlib import Path

import cv2
import numpy as np


def _starts(length, tile):
    if length <= tile:
        return [0]
    count = math.ceil((length - tile) / (tile * 0.8)) + 1
    return np.rint(np.linspace(0, length - tile, count)).astype(int).tolist()


class _Patch:
    def __init__(self, x, y, w, h, scale, mask):
        self.area = np.s_[y:y+h, x:x+w]
        self.size = (min(512, max(1, round(w*scale))), min(512, max(1, round(h*scale))))
        self.original = (w, h)
        self.selected = mask[self.area] > 0
        inside = self.selected.astype(np.uint8)
        # Predict a narrow collar of known pixels for matching color at the seam.
        self.collar = (cv2.dilate(inside, np.ones((9, 9), np.uint8)) > 0) & ~self.selected
        broad = (inside | self.collar).astype(np.float32)
        self.model_mask = (cv2.resize(broad, self.size, interpolation=cv2.INTER_AREA) > 0).astype(np.float32)
        # Smooth overlaps between neighboring predictions for long bars.
        edge_x = np.minimum(np.arange(w)+1, w-np.arange(w))
        edge_y = np.minimum(np.arange(h)+1, h-np.arange(h))
        self.weight = np.minimum(np.minimum(edge_x[None, :], edge_y[:, None]), 48).astype(np.float32)
        self.weight *= self.selected

    def correct(self, filled, frame):
        error = (frame[self.area].astype(np.float32) - filled) * self.collar[:, :, None]
        # Decay the collar correction into the hole. Broad differences deep in
        # an occlusion have no observed counterpart to correct against.
        smooth = cv2.GaussianBlur(error, (0, 0), 5)
        strength = cv2.GaussianBlur(self.collar.astype(np.float32), (0, 0), 5)
        return filled + smooth / np.maximum(strength[:, :, None], 0.14)


def _patches(mask):
    height, width = mask.shape
    near = cv2.dilate((mask > 0).astype(np.uint8), np.ones((33, 33), np.uint8))
    contours, _ = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    patches = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        dx, dy, w, h = cv2.boundingRect(mask[y:y+h, x:x+w])
        x += dx
        y += dy
        short = min(w, h)
        margin = max(42, min(round(short * 0.76), 160))
        x1, y1 = max(0, x-margin), max(0, y-margin)
        x2, y2 = min(width, x+w+margin), min(height, y+h+margin)
        # Keep small UI details at source resolution. For a large solid panel
        # zoom out far enough to provide visible evidence on opposite sides.
        scale = min(1., 512 / (short + 2*margin))
        tile = math.floor(512 / scale)
        patch_w, patch_h = min(tile, x2-x1), min(tile, y2-y1)
        for top in _starts(y2-y1, tile):
            for left in _starts(x2-x1, tile):
                patch = _Patch(x1+left, y1+top, patch_w, patch_h, scale, mask)
                if patch.selected.any():
                    patches.append(patch)
    return patches


def _pack(patches):
    """Pack independent strips into native model inputs without shrinking them."""
    pages = []
    remaining = sorted(patches, key=lambda p: (-p.size[1], -p.size[0]))
    while remaining:
        placements, deferred = [], []
        x = y = row_height = 0
        for patch in remaining:
            w, h = patch.size
            if x + w > 512:
                y += row_height
                x = row_height = 0
            if y + h > 512:
                deferred.append(patch)
                continue
            placements.append((patch, np.s_[y:y+h, x:x+w]))
            x += w
            row_height = max(row_height, h)
        pages.append(placements)
        remaining = deferred
    return pages


class _History:
    """Align earlier restored detail to the current patch and reject scene changes."""

    def __init__(self, area, mask):
        self.area = area
        self.known = mask[area] == 0
        h, w = self.known.shape
        self.grid = np.mgrid[:h, :w][::-1].transpose(1, 2, 0).astype(np.float32)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous = self.gray = None

    def blend(self, image):
        # Small clips/patches can fall below DIS's minimum pyramid dimensions.
        if min(self.known.shape) < 32 or not self.known.any():
            return image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.previous is not None:
            flow = self.flow.calc(gray, self.gray, None)
            coordinates = self.grid + flow
            old = cv2.remap(self.previous, coordinates, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            difference = np.max(cv2.absdiff(old, image), axis=2)
            nearby = cv2.GaussianBlur(difference.astype(np.float32), (0, 0), 2)
            if np.mean(difference[self.known] < 32) > 0.60:
                # Trust the current estimate when a moving object or effect
                # disagrees with history. Pixels newly revealed in the previous
                # camera position are direct observations and get more weight.
                donor = cv2.remap(self.known.astype(np.float32), coordinates, None, cv2.INTER_LINEAR)
                weight = (0.68 + 0.24*donor) * np.clip((52-nearby)/36, 0, 1)
                weight[self.known] = 0
                image = np.rint(image + (old.astype(np.float32)-image)*weight[:, :, None]).astype(np.uint8)
        self.previous = image.copy()
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image


class LamaRepair:
    def __init__(self, mask: np.ndarray, model: Path):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("From the project directory, install the AI extra with pip install '.[ai]'.") from error

        path = Path(model).resolve(strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise RuntimeError(f"Could not load LaMa model {path}: {error}") from error
        inputs = {node.name: node for node in self.session.get_inputs()}
        outputs = self.session.get_outputs()
        if (set(inputs) != {"image", "mask"} or len(outputs) != 1
                or not self._matches(inputs["image"], 3)
                or not self._matches(inputs["mask"], 1)
                or not self._matches(outputs[0], 3)):
            raise ValueError("Expected Carve's 512 x 512 lama_fp32.onnx model.")

        self.indices = np.flatnonzero(mask)
        if not self.indices.size:
            raise ValueError("LaMa needs at least one masked pixel.")
        patches = _patches(mask)
        self.pages = []
        # Keep blend accumulators only for selected pixels. Most of a 4K/8K
        # replay frame is unrelated to the UI and never enters the model.
        self.weight = np.zeros(self.indices.size, np.float32)
        for placements in _pack(patches):
            first = placements[0][0]
            page_mask = cv2.copyMakeBorder(first.model_mask, 0, 512-first.size[1], 0, 512-first.size[0],
                                           cv2.BORDER_REFLECT_101)
            for patch, slot in placements:
                page_mask[slot] = patch.model_mask
                y, x = np.nonzero(patch.selected)
                rows, columns = patch.area
                flat = (rows.start + y) * mask.shape[1] + columns.start + x
                patch.indices = np.searchsorted(self.indices, flat)
                self.weight[patch.indices] += patch.weight[patch.selected]
            self.pages.append((placements, page_mask[None, None]))

        # Blend once per connected group, after overlapping predictions agree.
        union = np.zeros(mask.shape, np.uint8)
        for patch in patches:
            union[patch.area] = 255
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.history = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = np.s_[y:y+h, x:x+w]
            self.history.append(_History(area, mask))
        self.last_context = []
        self.last_pixels = None

    @staticmethod
    def _matches(node, channels):
        return node.type == "tensor(float)" and node.shape[1:] == [channels, 512, 512]

    def apply(self, frame):
        result = frame.copy()
        output = result.reshape(-1, 3)
        # Screen recorders can repeat displayed frames at higher capture rates.
        # A held frame should reuse exactly the last repair, including its texture.
        if self.last_pixels is not None and all(
            np.array_equal(frame[region.area], previous)
            for region, previous in zip(self.history, self.last_context)
        ):
            output[self.indices] = self.last_pixels
            return result
        total = np.zeros((len(self.indices), 3), np.float32)
        for placements, model_mask in self.pages:
            # Extend the first patch into spare space. A black surround would
            # supply spurious edges when inpainting a mask at the image border.
            first = placements[0][0]
            context = cv2.resize(frame[first.area], first.size, interpolation=cv2.INTER_AREA)
            page = cv2.copyMakeBorder(context, 0, 512-first.size[1], 0, 512-first.size[0], cv2.BORDER_REFLECT_101)
            for patch, slot in placements:
                page[slot] = cv2.resize(frame[patch.area], patch.size, interpolation=cv2.INTER_AREA)
            image = np.ascontiguousarray(page[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            try:
                prediction, = self.session.run(None, {"image": image, "mask": model_mask})
            except Exception as error:
                raise RuntimeError(f"LaMa inference failed: {error}") from error
            prediction = prediction[0, ::-1].transpose(1, 2, 0)
            for patch, slot in placements:
                filled = cv2.resize(prediction[slot], patch.original, interpolation=cv2.INTER_LINEAR)
                corrected = patch.correct(filled, frame)[patch.selected]
                total[patch.indices] += corrected * patch.weight[patch.selected, None]

        output[self.indices] = np.clip(total / self.weight[:, None], 0, 255).astype(np.uint8)
        for history in self.history:
            result[history.area] = history.blend(result[history.area])
        self.last_context = [frame[region.area].copy() for region in self.history]
        self.last_pixels = output[self.indices]
        return result
