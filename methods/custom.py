"""Custom heuristic label masking using contour detection.

Herbarium labels are typically:
  - Bright / white rectangular patches
  - Smaller than the plant mount (< ~40 % of image area)
  - More axis-aligned and regular than the plant itself

Algorithm:
  1. Threshold for high-brightness pixels → candidate label pixels
  2. Morphological close to fill gaps within a label
  3. Find contours; filter by area and aspect ratio
  4. Paint accepted contour bounding-boxes onto the output mask
"""

from typing import Any, Dict

import cv2
import numpy as np

from .base import BaseMaskingMethod


class CustomMethod(BaseMaskingMethod):

    def __init__(self, config: Dict[str, Any] | None = None):
        super().__init__(config)
        self.name = "Custom (heuristic)"

        self.white_thresh = self.config.get("white_threshold", 190)
        self.min_area_ratio = self.config.get("min_area_ratio", 0.001)
        self.max_area_ratio = self.config.get("max_area_ratio", 0.40)
        self.ar_min = self.config.get("aspect_ratio_min", 0.05)
        self.ar_max = self.config.get("aspect_ratio_max", 20.0)
        self.dilation = self.config.get("dilation_kernel", 10)

    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        image_area = h * w

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # --- Step 1: brightness threshold ---
        _, bright = cv2.threshold(gray, self.white_thresh, 255, cv2.THRESH_BINARY)

        # --- Step 2: morphological close to fill label interiors ---
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, close_k, iterations=2)

        # Optional dilation to merge nearby bright regions
        if self.dilation > 0:
            dil_k = np.ones((self.dilation, self.dilation), np.uint8)
            closed = cv2.dilate(closed, dil_k, iterations=1)

        # --- Step 3: find and filter contours ---
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        mask = np.zeros((h, w), dtype=np.uint8)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_ratio = area / image_area

            if not (self.min_area_ratio < area_ratio < self.max_area_ratio):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh > 0 else 0
            if not (self.ar_min <= aspect <= self.ar_max):
                continue

            # Solidity check: labels are compact; exclude very irregular shapes.
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area > 0 and (area / hull_area) < 0.40:
                continue

            mask[y : y + bh, x : x + bw] = 1

        return mask
