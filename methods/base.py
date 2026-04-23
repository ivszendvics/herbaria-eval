"""Abstract base class for all herbarium label-masking methods."""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np


class BaseMaskingMethod(ABC):
    """Interface every masking method must implement.

    Subclasses override ``_predict_mask`` (pure inference) and optionally
    ``setup`` / ``teardown`` for model loading / cleanup.
    """

    def __init__(self, config: Dict[str, Any] | None = None):
        self.config = config or {}
        # Human-readable name used in reports; subclasses may override.
        self.name: str = self.__class__.__name__

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Load models / warm-up resources.  Called once before a batch."""

    def teardown(self) -> None:
        """Release resources.  Called once after a batch."""

    def is_available(self) -> bool:
        """Return False if required packages / checkpoints are missing."""
        return True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @abstractmethod
    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        """Predict label-region mask for a single RGB image.

        Args:
            image: uint8 RGB array of shape (H, W, 3).

        Returns:
            uint8 binary array of shape (H, W).
            1 = label region to be masked, 0 = keep.
        """

    def predict(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run ``_predict_mask`` and measure wall-clock time.

        Returns:
            (mask, elapsed_seconds)
        """
        t0 = time.perf_counter()
        mask = self._predict_mask(image)
        elapsed = time.perf_counter() - t0

        # Guarantee binary uint8 output regardless of subclass implementation.
        mask = (mask > 0).astype(np.uint8)
        return mask, elapsed
