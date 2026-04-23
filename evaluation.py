"""Pixel-wise evaluation metrics for binary label masks."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Per-image metrics
# ---------------------------------------------------------------------------

def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute pixel-wise binary classification metrics.

    Both arrays must be uint8 with values in {0, 1}.
    Convention: 1 = label region (positive class).

    Returns:
        dict with keys: precision, recall, f1, iou, tp, fp, fn, tn.
    """
    p = pred.astype(bool).ravel()
    g = gt.astype(bool).ravel()

    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    tn = int(np.sum(~p & ~g))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_results(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute mean ± std for each numeric metric across all records."""
    df = pd.DataFrame(records)
    numeric = ["precision", "recall", "f1", "iou", "runtime_s"]
    agg = {}
    for col in numeric:
        if col in df.columns:
            agg[f"{col}_mean"] = float(df[col].mean())
            agg[f"{col}_std"] = float(df[col].std())
    return agg


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def build_summary_table(
    all_results: Dict[str, List[Dict[str, Any]]]
) -> pd.DataFrame:
    """Build a wide-format summary DataFrame: one row per method.

    Args:
        all_results: {method_name: [per-image record dicts]}
    """
    rows = []
    for method_name, records in all_results.items():
        agg = aggregate_results(records)
        rows.append(
            {
                "Method": method_name,
                "Precision": f"{agg.get('precision_mean', 0):.4f} ± {agg.get('precision_std', 0):.4f}",
                "Recall": f"{agg.get('recall_mean', 0):.4f} ± {agg.get('recall_std', 0):.4f}",
                "F1": f"{agg.get('f1_mean', 0):.4f} ± {agg.get('f1_std', 0):.4f}",
                "IoU": f"{agg.get('iou_mean', 0):.4f} ± {agg.get('iou_std', 0):.4f}",
                "Runtime/img (s)": f"{agg.get('runtime_s_mean', 0):.3f} ± {agg.get('runtime_s_std', 0):.3f}",
            }
        )
    return pd.DataFrame(rows)


def build_per_image_dataframe(
    all_results: Dict[str, List[Dict[str, Any]]]
) -> pd.DataFrame:
    """Build a long-format DataFrame: one row per (method, image)."""
    records = []
    for method_name, method_records in all_results.items():
        for r in method_records:
            records.append({"method": method_name, **r})
    return pd.DataFrame(records)
