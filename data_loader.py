"""Herbarium dataset loader — pairs images with ground-truth label masks."""

import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Sample:
    name: str
    image_path: Path
    mask_path: Optional[Path]
    image: Optional[np.ndarray] = field(default=None, repr=False)
    gt_mask: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def has_gt(self) -> bool:
        return self.mask_path is not None


class HerbariumDataLoader:
    """Load herbarium images and paired ground-truth masks.

    Expects:
        images_dir/  *.jpg / *.png / *.tif …
        masks_dir/   same stems, any supported extension
    Masks are binarised to uint8: 1 = label region, 0 = background.
    """

    _MASK_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        extensions: Optional[List[str]] = None,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.extensions = extensions or [
            ".jpg", ".jpeg", ".png", ".tif", ".tiff"
        ]
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_all(self, load_arrays: bool = True) -> List[Sample]:
        """Return a list of Sample objects, optionally with loaded arrays."""
        paths = self._collect_image_paths()
        if not paths:
            raise RuntimeError(
                f"No images found in {self.images_dir} "
                f"(extensions: {self.extensions})"
            )

        samples = []
        for img_path in sorted(paths):
            mask_path = self._find_mask(img_path)
            sample = Sample(
                name=img_path.stem,
                image_path=img_path,
                mask_path=mask_path,
            )
            if load_arrays:
                sample.image = self._load_image(img_path)
                if mask_path is not None:
                    sample.gt_mask = self._load_mask(mask_path)
            samples.append(sample)

        n_gt = sum(1 for s in samples if s.has_gt)
        print(f"Loaded {len(samples)} images, {n_gt} with ground-truth masks.")
        return samples

    def __len__(self) -> int:
        return len(self._collect_image_paths())

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _collect_image_paths(self) -> List[Path]:
        paths: List[Path] = []
        for ext in self.extensions:
            paths.extend(self.images_dir.glob(f"*{ext}"))
            paths.extend(self.images_dir.glob(f"*{ext.upper()}"))
        return list(set(paths))

    def _find_mask(self, image_path: Path) -> Optional[Path]:
        stem = image_path.stem
        for ext in self._MASK_EXTS:
            candidate = self.masks_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _load_mask(path: Path) -> np.ndarray:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read mask: {path}")
        return (mask > 127).astype(np.uint8)
