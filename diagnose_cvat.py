#!/usr/bin/env python3
"""Diagnose CVAT SegmentationClass export format.

Run this before convert_cvat_masks.py to understand what's actually
in the exported PNG files.

Usage:
    python diagnose_cvat.py --cvat path/to/unzipped_cvat_export/
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def diagnose(cvat_dir: Path) -> None:
    seg_dir = cvat_dir / "SegmentationClass"
    labelmap_path = cvat_dir / "labelmap.txt"

    # --- Labelmap ---
    print("\n=== labelmap.txt ===")
    if labelmap_path.exists():
        print(labelmap_path.read_text())
    else:
        print("NOT FOUND")

    # --- Pick first PNG ---
    pngs = sorted(seg_dir.glob("*.png"))
    if not pngs:
        print("No PNGs found in SegmentationClass/")
        return

    sample = pngs[0]
    print(f"\n=== Inspecting: {sample.name} ===")

    # PIL — preserves palette info
    pil_img = Image.open(sample)
    print(f"PIL mode : {pil_img.mode}")          # P = palette, L = grayscale, RGB = colour
    print(f"PIL size : {pil_img.size}")

    if pil_img.mode == "P":
        print("→ Palette (indexed) PNG detected")
        arr = np.array(pil_img)                  # pixel values = class indices
        unique_indices = np.unique(arr)
        print(f"  Unique class indices in image: {unique_indices}")
        palette = pil_img.getpalette()           # flat R,G,B list length 768
        for idx in unique_indices:
            r, g, b = palette[idx*3], palette[idx*3+1], palette[idx*3+2]
            print(f"  Index {idx:3d} → RGB({r:3d},{g:3d},{b:3d})")
    else:
        arr_rgb = np.array(pil_img.convert("RGB"))
        unique_colors = np.unique(arr_rgb.reshape(-1, 3), axis=0)
        print(f"→ {pil_img.mode} PNG, unique colors found: {len(unique_colors)}")
        for color in unique_colors[:20]:         # cap at 20 to avoid spam
            count = int(np.sum(np.all(arr_rgb == color, axis=2)))
            print(f"  RGB{tuple(color)}  ×{count:,} px")

    # OpenCV reading (what convert_cvat_masks.py sees)
    cv_img = cv2.imread(str(sample))
    print(f"\nOpenCV shape : {cv_img.shape}  dtype: {cv_img.dtype}")
    flat = cv_img.reshape(-1, 3)
    unique_bgr = np.unique(flat, axis=0)
    print(f"OpenCV unique BGR values ({len(unique_bgr)} total):")
    for bgr in unique_bgr[:20]:
        count = int(np.sum(np.all(flat == bgr, axis=1)))
        print(f"  BGR{tuple(bgr)} → RGB{tuple(bgr[::-1])}  ×{count:,} px")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvat", required=True)
    args = parser.parse_args()
    diagnose(Path(args.cvat))


if __name__ == "__main__":
    main()
