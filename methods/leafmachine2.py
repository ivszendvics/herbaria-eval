"""LeafMachine2-style label masking via YOLOv8 bounding-box detection.

LeafMachine2 trains a custom YOLO model to detect herbarium components
(labels, rulers, scale bars, …).  Here we approximate that with a
COCO-pretrained YOLOv8 model: every bounding box that is not implausibly
large (≥ the whole plant) or too small (noise) is treated as a label region.

With herbarium-fine-tuned weights the results would be significantly better;
swap ``model`` in config.yaml to use custom weights.
"""

from typing import Any, Dict

import cv2
import numpy as np

from .base import BaseMaskingMethod


class LeafMachine2Method(BaseMaskingMethod):

    def __init__(self, config: Dict[str, Any] | None = None):
        super().__init__(config)
        self.name = "LeafMachine2 (YOLO)"
        self._model = None
        self._available = False

        self.model_path = self.config.get("model", "yolov8n.pt")
        self.conf = self.config.get("conf_threshold", 0.25)
        self.iou = self.config.get("iou_threshold", 0.45)
        self.img_size = self.config.get("img_size", 640)
        self.min_area = self.config.get("min_area_ratio", 0.001)
        self.max_area = self.config.get("max_area_ratio", 0.65)

    def setup(self) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            self._available = True
            print(f"[LeafMachine2] Loaded YOLO model: {self.model_path}")
        except ImportError:
            print(
                "[LeafMachine2] 'ultralytics' not installed. "
                "Run: pip install ultralytics"
            )
        except Exception as exc:
            print(f"[LeafMachine2] Model load failed: {exc}")

    def is_available(self) -> bool:
        return self._available

    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        if not self._available or self._model is None:
            return mask

        results = self._model(
            image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.img_size,
            verbose=False,
        )

        if not results or len(results[0].boxes) == 0:
            return mask

        image_area = h * w
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

        for x1, y1, x2, y2 in boxes:
            # Clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            area_ratio = ((x2 - x1) * (y2 - y1)) / image_area

            if self.min_area < area_ratio < self.max_area:
                mask[y1:y2, x1:x2] = 1

        return mask
