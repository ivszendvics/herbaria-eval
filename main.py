#!/usr/bin/env python3
"""Herbarium label-masking evaluation pipeline.

Usage:
    python main.py                         # use config.yaml defaults
    python main.py --config config.yaml
    python main.py --images images/ --masks masks/ --output results/
    python main.py --methods leafmachine2 hespi   # run only specific methods
    python main.py --no-vis                       # skip visualisations
    python main.py --jobs 4                       # parallel workers
"""

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from tabulate import tabulate
from tqdm import tqdm

from data_loader import HerbariumDataLoader, Sample
from evaluation import build_per_image_dataframe, build_summary_table, compute_metrics
from methods import REGISTRY
from methods.base import BaseMaskingMethod
from utils import ensure_dir, print_section
from visualize import plot_metric_bars, visualise_batch


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_cli_overrides(cfg: Dict, args: argparse.Namespace) -> Dict:
    if args.images:
        cfg["data"]["images_dir"] = args.images
    if args.masks:
        cfg["data"]["masks_dir"] = args.masks
    if args.output:
        cfg["evaluation"]["output_dir"] = args.output
    if args.jobs is not None:
        cfg["processing"]["n_jobs"] = args.jobs
    if args.methods:
        for name in REGISTRY:
            cfg["methods"].setdefault(name, {})["enabled"] = name in args.methods
    return cfg


# ---------------------------------------------------------------------------
# Method runner
# ---------------------------------------------------------------------------

def run_method_on_samples(
    method: BaseMaskingMethod,
    samples: List[Sample],
) -> List[Dict[str, Any]]:
    """Run *method* on all *samples*; return per-image metric records."""
    records: List[Dict[str, Any]] = []

    for sample in tqdm(samples, desc=f"  {method.name}", leave=False, ncols=80):
        if sample.image is None:
            continue

        pred_mask, runtime = method.predict(sample.image)

        # Resize pred to match GT if shapes differ (e.g. YOLO resizes internally)
        if sample.gt_mask is not None:
            gh, gw = sample.gt_mask.shape[:2]
            ph, pw = pred_mask.shape[:2]
            if (ph, pw) != (gh, gw):
                import cv2
                pred_mask = cv2.resize(
                    pred_mask, (gw, gh), interpolation=cv2.INTER_NEAREST
                )

        row: Dict[str, Any] = {
            "image": sample.name,
            "runtime_s": round(runtime, 4),
        }

        if sample.gt_mask is not None:
            metrics = compute_metrics(pred_mask, sample.gt_mask)
            row.update(metrics)
        else:
            row.update({"precision": None, "recall": None, "f1": None, "iou": None})

        records.append(row)

    return records


def run_method_parallel(
    method: BaseMaskingMethod,
    samples: List[Sample],
    n_jobs: int,
) -> List[Dict[str, Any]]:
    """Parallel wrapper using joblib.  Falls back to sequential if n_jobs==1."""
    if n_jobs == 1:
        return run_method_on_samples(method, samples)

    from joblib import Parallel, delayed

    def _single(sample: Sample) -> Dict[str, Any]:
        if sample.image is None:
            return {}
        pred_mask, runtime = method.predict(sample.image)
        if sample.gt_mask is not None:
            gh, gw = sample.gt_mask.shape[:2]
            ph, pw = pred_mask.shape[:2]
            if (ph, pw) != (gh, gw):
                import cv2
                pred_mask = cv2.resize(pred_mask, (gw, gh), interpolation=cv2.INTER_NEAREST)
            metrics = compute_metrics(pred_mask, sample.gt_mask)
        else:
            metrics = {"precision": None, "recall": None, "f1": None, "iou": None}
        return {"image": sample.name, "runtime_s": round(runtime, 4), **metrics}

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_single)(s) for s in tqdm(samples, desc=f"  {method.name}", ncols=80)
    )
    return [r for r in results if r]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Herbarium label-masking evaluation")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--images", default=None, help="Override images directory")
    p.add_argument("--masks", default=None, help="Override masks directory")
    p.add_argument("--output", default=None, help="Override output directory")
    p.add_argument("--methods", nargs="+", choices=list(REGISTRY.keys()),
                   help="Run only these methods")
    p.add_argument("--no-vis", action="store_true", help="Skip visualisations")
    p.add_argument("--jobs", type=int, default=None, help="Parallel workers")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # --- Config ---
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, args)

    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]
    proc_cfg = cfg["processing"]

    out_dir = ensure_dir(eval_cfg["output_dir"])
    vis_dir = ensure_dir(out_dir / "visualizations")

    # --- Data ---
    print_section("Loading data")
    loader = HerbariumDataLoader(
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        extensions=data_cfg.get("extensions"),
    )
    samples = loader.load_all(load_arrays=True)

    if not samples:
        print("No samples found. Exiting.")
        sys.exit(1)

    n_jobs = proc_cfg.get("n_jobs", 1)

    # --- Run methods ---
    all_results: Dict[str, List[Dict]] = {}
    all_pred_masks: Dict[str, Dict[str, np.ndarray]] = {}

    for method_key, MethodClass in REGISTRY.items():
        method_cfg = cfg["methods"].get(method_key, {})
        if not method_cfg.get("enabled", True):
            print(f"\n[skip] {method_key}")
            continue

        print_section(f"Running: {method_key}")
        method = MethodClass(config=method_cfg)
        method.setup()

        if not method.is_available():
            print(f"  Method unavailable — skipping.")
            continue

        records = run_method_parallel(method, samples, n_jobs)
        method.teardown()

        if records:
            all_results[method.name] = records

            # Cache predicted masks for visualisation (re-run if needed)
            # We run again only if visualisations are enabled and cache is empty.
            if eval_cfg.get("save_visualizations") and not args.no_vis:
                pred_cache: Dict[str, np.ndarray] = {}
                for sample in samples:
                    if sample.image is not None:
                        pred, _ = method.predict(sample.image)
                        pred_cache[sample.name] = pred
                all_pred_masks[method.name] = pred_cache

    if not all_results:
        print("\nNo results produced. Check that at least one method is available.")
        sys.exit(1)

    # --- Summary table ---
    print_section("Results Summary")
    summary_df = build_summary_table(all_results)
    print(tabulate(summary_df, headers="keys", tablefmt="fancy_grid", showindex=False))

    # --- Save outputs ---
    if eval_cfg.get("save_csv", True):
        per_img_df = build_per_image_dataframe(all_results)
        csv_path = out_dir / "per_image_metrics.csv"
        per_img_df.to_csv(csv_path, index=False)
        print(f"\nPer-image CSV saved: {csv_path}")

        summary_path = out_dir / "summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary CSV saved:   {summary_path}")

    # --- Visualisations ---
    if eval_cfg.get("save_visualizations") and not args.no_vis and all_pred_masks:
        print_section("Generating visualisations")
        n_vis = eval_cfg.get("n_visualizations", 10)
        visualise_batch(samples, all_pred_masks, vis_dir, n=n_vis)

        for metric in ("f1", "iou", "precision", "recall"):
            plot_metric_bars(summary_df, metric, out_dir / f"bar_{metric}.png")
        print(f"Metric bar charts saved to {out_dir}/")

    print_section("Done")
    print(f"All outputs in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
