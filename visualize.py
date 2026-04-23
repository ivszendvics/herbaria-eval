"""Visualisation utilities — side-by-side comparison grids."""

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from utils import ensure_dir


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(255, 50, 50), alpha=0.45) -> np.ndarray:
    """Return a copy of *image* with *mask* regions tinted."""
    out = image.copy().astype(float)
    for c, val in enumerate(color):
        out[:, :, c] = np.where(mask > 0, out[:, :, c] * (1 - alpha) + val * alpha, out[:, :, c])
    return np.clip(out, 0, 255).astype(np.uint8)


def visualise_sample(
    image: np.ndarray,
    gt_mask: Optional[np.ndarray],
    pred_masks: Dict[str, np.ndarray],
    sample_name: str,
    out_dir: Path,
) -> None:
    """Save a comparison figure for one sample.

    Layout: original | gt | method1 | method2 | …
    """
    method_names = list(pred_masks.keys())
    n_cols = 2 + len(method_names)  # original + gt + each method

    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
    fig.suptitle(sample_name, fontsize=11, y=1.01)

    # Original
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    # Ground truth
    if gt_mask is not None:
        axes[1].imshow(overlay_mask(image, gt_mask, color=(50, 200, 50)))
        axes[1].set_title("Ground Truth")
    else:
        axes[1].imshow(image)
        axes[1].set_title("GT (none)")
    axes[1].axis("off")

    # Each method
    for col_idx, name in enumerate(method_names, start=2):
        pred = pred_masks[name]
        axes[col_idx].imshow(overlay_mask(image, pred))
        axes[col_idx].set_title(name, fontsize=8)
        axes[col_idx].axis("off")

    plt.tight_layout()
    out_path = out_dir / f"{sample_name}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def visualise_batch(
    samples,
    all_pred_masks: Dict[str, Dict[str, np.ndarray]],
    out_dir: str | Path,
    n: int = 10,
) -> None:
    """Save comparison figures for up to *n* samples.

    Args:
        samples:         list of Sample objects.
        all_pred_masks:  {method_name: {sample_name: mask}}.
        out_dir:         output directory.
        n:               max number of samples to visualise; -1 for all.
    """
    out_dir = ensure_dir(out_dir)
    subset = samples if n < 0 else samples[:n]

    for sample in subset:
        if sample.image is None:
            continue
        pred_for_sample = {
            method: preds.get(sample.name, np.zeros(sample.image.shape[:2], dtype=np.uint8))
            for method, preds in all_pred_masks.items()
        }
        visualise_sample(
            image=sample.image,
            gt_mask=sample.gt_mask,
            pred_masks=pred_for_sample,
            sample_name=sample.name,
            out_dir=out_dir,
        )
    print(f"[visualise] Saved {len(subset)} figures to {out_dir}/")


def plot_metric_bars(summary_df, metric: str, out_path: Path) -> None:
    """Bar chart comparing methods on a single metric."""
    import re

    # Extract mean from strings like "0.8123 ± 0.0456"
    def parse_mean(s):
        m = re.match(r"([\d.]+)", str(s))
        return float(m.group(1)) if m else 0.0

    col_map = {
        "f1": "F1",
        "iou": "IoU",
        "precision": "Precision",
        "recall": "Recall",
    }
    col = col_map.get(metric.lower(), metric)
    if col not in summary_df.columns:
        return

    means = summary_df[col].apply(parse_mean)
    methods = summary_df["Method"]

    fig, ax = plt.subplots(figsize=(max(6, len(methods) * 1.5), 4))
    bars = ax.bar(methods, means, color="steelblue", edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(col)
    ax.set_title(f"Method comparison — {col}")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
