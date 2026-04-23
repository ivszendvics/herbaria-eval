"""Hespi-style label masking via text / OCR region detection.

Hespi localises herbarium label regions by detecting text.  We approximate
this with EasyOCR (preferred, no separate model download) or OpenCV's EAST
text detector.  Detected word-level bounding boxes are dilated and merged to
produce contiguous label-block masks.
"""

import warnings
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .base import BaseMaskingMethod

# EasyOCR internally sets pin_memory=True in its DataLoader, which MPS does
# not support.  The operation silently falls back to unpinned memory, so this
# warning is safe to suppress.
warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*not supported on MPS.*",
    category=UserWarning,
)


class HespiMethod(BaseMaskingMethod):

    def __init__(self, config: Dict[str, Any] | None = None):
        super().__init__(config)
        self.name = "Hespi (text detection)"
        self._reader = None          # EasyOCR reader
        self._east_net = None        # OpenCV EAST DNN
        self._available = False

        self.backend = self.config.get("backend", "easyocr")
        self.east_path = self.config.get("east_model_path", "models/frozen_east_text_detection.pb")
        self.east_conf = self.config.get("east_confidence", 0.5)
        self.east_nms = self.config.get("east_nms_threshold", 0.4)
        self.languages = self.config.get("easyocr_languages", ["en"])
        self.min_conf = self.config.get("min_confidence", 0.3)
        self.dilation = self.config.get("dilation_kernel", 30)
        # Resize longest edge to this before OCR — major speed boost on CPU/MPS.
        # Boxes are scaled back to original resolution automatically.
        self.max_side = self.config.get("max_side", 1024)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        if self.backend == "easyocr":
            self._setup_easyocr()
        else:
            self._setup_east()

    def _setup_easyocr(self) -> None:
        try:
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=False, verbose=False)
            self._available = True
            print("[Hespi] EasyOCR reader ready.")
        except ImportError:
            print("[Hespi] 'easyocr' not installed. Run: pip install easyocr")
        except Exception as exc:
            print(f"[Hespi] EasyOCR init failed: {exc}")

    def _setup_east(self) -> None:
        import os

        if not os.path.exists(self.east_path):
            print(
                f"[Hespi] EAST model not found at {self.east_path}. "
                "Run: python download_models.py --model east"
            )
            return
        try:
            self._east_net = cv2.dnn.readNet(self.east_path)
            self._available = True
            print("[Hespi] EAST model loaded.")
        except Exception as exc:
            print(f"[Hespi] EAST load failed: {exc}")

    def is_available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if not self._available:
            return np.zeros((h, w), dtype=np.uint8)

        if self.backend == "easyocr":
            boxes = self._detect_easyocr(image)
        else:
            boxes = self._detect_east(image, h, w)

        return self._boxes_to_mask(boxes, h, w)

    def _detect_easyocr(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        results = self._reader.readtext(image)
        boxes = []
        for (quad, _text, conf) in results:
            if conf < self.min_conf:
                continue
            # quad: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
        return boxes

    def _detect_east(
        self, image: np.ndarray, orig_h: int, orig_w: int
    ) -> List[Tuple[int, int, int, int]]:
        # EAST requires multiples-of-32 dimensions
        new_h = (orig_h // 32) * 32
        new_w = (orig_w // 32) * 32
        resized = cv2.resize(image, (new_w, new_h))

        blob = cv2.dnn.blobFromImage(
            resized, 1.0, (new_w, new_h),
            (123.68, 116.78, 103.94), swapRB=True, crop=False,
        )
        self._east_net.setInput(blob)
        scores, geometry = self._east_net.forward(
            ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]
        )

        rects, confidences = self._decode_east(scores, geometry, self.east_conf)
        if not rects:
            return []

        indices = cv2.dnn.NMSBoxesRotated(
            rects, confidences, self.east_conf, self.east_nms
        )
        scale_x = orig_w / new_w
        scale_y = orig_h / new_h

        boxes = []
        for i in indices:
            cx, cy = rects[i[0]].center
            bw, bh = rects[i[0]].size
            x1 = int((cx - bw / 2) * scale_x)
            y1 = int((cy - bh / 2) * scale_y)
            x2 = int((cx + bw / 2) * scale_x)
            y2 = int((cy + bh / 2) * scale_y)
            boxes.append((x1, y1, x2, y2))
        return boxes

    @staticmethod
    def _decode_east(scores, geometry, min_conf):
        rects, confidences = [], []
        rows, cols = scores.shape[2:4]
        for y in range(rows):
            s = scores[0, 0, y]
            x0, x1, x2, x3, angle = [geometry[0, i, y] for i in range(5)]
            for x in range(cols):
                if s[x] < min_conf:
                    continue
                offset_x, offset_y = x * 4.0, y * 4.0
                cos_a, sin_a = np.cos(angle[x]), np.sin(angle[x])
                h = x0[x] + x2[x]
                w = x1[x] + x3[x]
                cx = offset_x + cos_a * x1[x] + sin_a * x0[x]
                cy = offset_y - sin_a * x1[x] + cos_a * x0[x]
                rects.append(((cx, cy), (w, h), -angle[x] * 180 / np.pi))
                confidences.append(float(s[x]))
        return rects, confidences

    def _boxes_to_mask(
        self, boxes: List[Tuple[int, int, int, int]], h: int, w: int
    ) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1

        # Dilate to merge nearby text regions into coherent label blocks.
        if self.dilation > 0:
            k = np.ones((self.dilation, self.dilation), np.uint8)
            mask = cv2.dilate(mask, k, iterations=1)

        return mask
