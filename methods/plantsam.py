"""PlantSAM-style label masking via foreground segmentation.

PlantSAM uses SAM to segment the plant from the herbarium sheet; everything
that is NOT the main plant segment is treated as a label / artefact region.

We implement two backends:
  - mobile_sam  : MobileSAM (~40 MB checkpoint), fast on CPU.
  - grabcut     : OpenCV GrabCut, zero extra downloads — used as fallback.
"""

from typing import Any, Dict

import cv2
import numpy as np

from .base import BaseMaskingMethod
from utils import get_device


class PlantSAMMethod(BaseMaskingMethod):

    def __init__(self, config: Dict[str, Any] | None = None):
        super().__init__(config)
        self.name = "PlantSAM (segmentation)"
        self._mask_generator = None
        self._available = False

        self.backend = self.config.get("backend", "mobile_sam")
        self.checkpoint = self.config.get("checkpoint", "models/mobile_sam.pt")
        self.device = get_device(self.config.get("device", "auto"))
        self.points_per_side = self.config.get("points_per_side", 16)
        self.pred_iou_thresh = self.config.get("pred_iou_thresh", 0.80)
        self.stability_thresh = self.config.get("stability_score_thresh", 0.90)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        if self.backend == "mobile_sam":
            self._setup_mobile_sam()
        if not self._available:
            print("[PlantSAM] Falling back to GrabCut.")
            self.backend = "grabcut"
            self._available = True

    def _setup_mobile_sam(self) -> None:
        import os

        if not os.path.exists(self.checkpoint):
            print(
                f"[PlantSAM] MobileSAM checkpoint not found at {self.checkpoint}. "
                "Run: python download_models.py --model mobile_sam"
            )
            return
        try:
            from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry

            model = sam_model_registry["vit_t"](checkpoint=self.checkpoint)
            model.to(self.device).eval()
            self._mask_generator = SamAutomaticMaskGenerator(
                model,
                points_per_side=self.points_per_side,
                pred_iou_thresh=self.pred_iou_thresh,
                stability_score_thresh=self.stability_thresh,
            )
            self._available = True
            print(f"[PlantSAM] MobileSAM loaded on {self.device}.")
        except ImportError:
            print("[PlantSAM] 'mobile-sam' not installed. Run: pip install mobile-sam")
        except Exception as exc:
            print(f"[PlantSAM] MobileSAM init failed: {exc}")

    def is_available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if not self._available:
            return np.zeros((h, w), dtype=np.uint8)

        if self.backend == "mobile_sam" and self._mask_generator is not None:
            return self._sam_predict(image)
        return self._grabcut_predict(image)

    def _sam_predict(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        masks = self._mask_generator.generate(image)
        if not masks:
            return self._grabcut_predict(image)

        plant_seg = self._find_plant_segment(masks, image, h, w)
        return (~plant_seg).astype(np.uint8)

    def _find_plant_segment(self, masks, image, h, w) -> np.ndarray:
        """Score each SAM segment for plant-likeness; return the best one."""
        image_area = h * w
        best_seg = None
        best_score = -np.inf

        for m in masks:
            seg = m["segmentation"]
            area_ratio = m["area"] / image_area

            # Ignore implausibly tiny or nearly full-image masks.
            if area_ratio < 0.05 or area_ratio > 0.92:
                continue

            pixels = image[seg]
            if pixels.size == 0:
                continue

            r, g, b = pixels[:, 0].astype(float), pixels[:, 1].astype(float), pixels[:, 2].astype(float)
            # Green excess: plants tend to have g > max(r, b)
            greenness = np.mean(g - np.maximum(r, b))

            # Centrality: plants usually occupy the centre of the mount.
            ys, xs = np.where(seg)
            cx, cy = xs.mean() / w, ys.mean() / h
            centrality = 1.0 - 2.0 * np.hypot(cx - 0.5, cy - 0.5)

            score = greenness * 0.5 + centrality * 20.0 + area_ratio * 25.0

            if score > best_score:
                best_score = score
                best_seg = seg

        if best_seg is None:
            # Last resort: largest segment
            best_seg = max(masks, key=lambda m: m["area"])["segmentation"]

        return best_seg

    def _grabcut_predict(self, image: np.ndarray) -> np.ndarray:
        """GrabCut foreground/background segmentation as a lightweight fallback."""
        h, w = image.shape[:2]
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        margin = int(min(h, w) * 0.08)
        rect = (margin, margin, w - 2 * margin, h - 2 * margin)

        gc_mask = np.zeros((h, w), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)

        try:
            cv2.grabCut(bgr, gc_mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return np.zeros((h, w), dtype=np.uint8)

        plant = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0
        ).astype(np.uint8)

        # Label = not plant
        return (1 - plant).astype(np.uint8)
