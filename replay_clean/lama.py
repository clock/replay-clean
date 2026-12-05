"""Local CPU inference for Carve's 512-pixel big-LaMa ONNX export."""

import os
from pathlib import Path

import cv2
import numpy as np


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

        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            raise ValueError("LaMa needs at least one masked pixel.")
        height, width = mask.shape
        # Include enough scenery to infer geometry, and keep small prompts detailed.
        side = max(256, round(max(w, h) * 1.4))
        crop_width, crop_height = min(width, side), min(height, side)
        x = max(0, min(width - crop_width, x + (w - crop_width) // 2))
        y = max(0, min(height - crop_height, y + (h - crop_height) // 2))
        self.crop = np.s_[y:y + crop_height, x:x + crop_width]
        self.selected = mask[self.crop] != 0
        self.crop_size = (crop_width, crop_height)
        scale = 512 / max(self.crop_size)
        self.sized = (max(1, round(crop_width * scale)), max(1, round(crop_height * scale)))
        width_pad, height_pad = 512 - self.sized[0], 512 - self.sized[1]
        self.left, self.top = width_pad // 2, height_pad // 2
        self.padding = (self.top, height_pad - self.top, self.left, width_pad - self.left)

        resized = self._prepare(self.selected.astype(np.float32))
        # Include downsampling footprints near the edge of an opaque UI element.
        erase = cv2.dilate((resized > 0).astype(np.float32), np.ones((3, 3), np.uint8))
        self.model_mask = erase[None, None]

    @staticmethod
    def _matches(node, channels):
        return node.type == "tensor(float)" and node.shape[1:] == [channels, 512, 512]

    def _prepare(self, crop):
        resized = cv2.resize(crop, self.sized, interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(resized, *self.padding, borderType=cv2.BORDER_REFLECT_101)

    def apply(self, frame):
        result = frame.copy()
        crop = result[self.crop]
        rgb = cv2.cvtColor(self._prepare(crop), cv2.COLOR_BGR2RGB)
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        try:
            prediction, = self.session.run(None, {"image": image, "mask": self.model_mask})
        except Exception as error:
            raise RuntimeError(f"LaMa inference failed: {error}") from error
        # This export returns RGB values scaled to [0, 255].
        bgr = np.clip(prediction[0, ::-1].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        unpadded = bgr[self.top:self.top + self.sized[1], self.left:self.left + self.sized[0]]
        filled = cv2.resize(unpadded, self.crop_size, interpolation=cv2.INTER_LINEAR)
        np.copyto(crop, filled, where=self.selected[:, :, None])
        return result
