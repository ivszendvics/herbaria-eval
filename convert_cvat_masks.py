#!/usr/bin/env python3
"""Convert CVAT 'Segmentation mask 1.1' export to binary masks.

Handles both PNG formats CVAT may produce:
  - Palette / indexed PNG  (mode "P"): pixel value = class index
  - RGB PNG                (mode "RGB"): pixel color = class color from labelmap

Writes clean binary PNGs: white (255) = label region, black (0) = background.

Usage:
    python convert_cvat_masks.py --cvat path/to/cvat_export/
    python convert_cvat_masks.py --cvat path/to/cvat_export/ --label label_region
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Labelmap parsing
# ---------------------------------------------------------------------------

def parse_labelmap(labelmap_path: Path) -> dict[str, tuple[int, int, int]]:
    """Parse CVAT labelmap.txt into {class_name: (R, G, B)}."""
    classes = {}
    for line in labelmap_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(":")
        if len(parts) < 2:
            continue
        name = parts[0].strip()
        rgb_str = parts[1].strip()
        try:
            r, g, b = [int(v) for v in rgb_str.split(",")]
            classes[name] = (r, g, b)
        except ValueError:
            continue
    return classes


# ---------------------------------------------------------------------------
# Single-image conversion (handles palette and RGB PNGs)
# ---------------------------------------------------------------------------

def mask_from_palette_png(
    pil_img: Image.Image,
    target_color: tuple[int, int, int],
) -> np.ndarray:
    """For indexed/palette PNGs: find the palette index matching target_color,
    then return a binary array where that index is 1."""
    palette = pil_img.getpalette()          # flat [R,G,B, R,G,B, …] length 768
    r_t, g_t, b_t = target_color
    target_idx = None
    for i in range(256):
        r, g, b = palette[i * 3], palette[i * 3 + 1], palette[i * 3 + 2]
        if r == r_t and g == g_t and b == b_t:
            target_idx = i
            break

    if target_idx is None:
        # Fallback: any index that is not the background index (usually 0)
        arr = np.array(pil_img)
        print(
            f"    [warn] Target color RGB{target_color} not found in palette. "
            f"Unique indices in image: {np.unique(arr).tolist()}"
        )
        return np.zeros(arr.shape, dtype=np.uint8)

    arr = np.array(pil_img)
    return (arr == target_idx).astype(np.uint8)


def mask_from_rgb_png(
    pil_img: Image.Image,
    target_color: tuple[int, int, int],
    tolerance: int = 10,
) -> np.ndarray:
    """For RGB PNGs: match pixels by color with tolerance."""
    arr = np.array(pil_img.convert("RGB"))
    r_t, g_t, b_t = target_color
    match = (
        (np.abs(arr[:, :, 0].astype(int) - r_t) <= tolerance) &
        (np.abs(arr[:, :, 1].astype(int) - g_t) <= tolerance) &
        (np.abs(arr[:, :, 2].astype(int) - b_t) <= tolerance)
    )
    return match.astype(np.uint8)


# ---------------------------------------------------------------------------
# Batch conversion
# ---------------------------------------------------------------------------

def convert_masks(
    seg_dir: Path,
    out_dir: Path,
    target_color: tuple[int, int, int],
    tolerance: int = 10,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_files = sorted(seg_dir.glob("*.png"))

    if not png_files:
        print(f"  No PNG files found in {seg_dir}")
        return 0

    converted = 0
    for src in png_files:
        pil_img = Image.open(src)

        if pil_img.mode == "P":
            binary = mask_from_palette_png(pil_img, target_color)
        else:
            binary = mask_from_rgb_png(pil_img, target_color, tolerance)

        n_label_px = int(binary.sum())
        out_path = out_dir / src.with_suffix(".png").name
        cv2.imwrite(str(out_path), binary * 255)
        print(f"  {src.name}  →  {n_label_px:,} label pixels")
        converted += 1

    return converted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CVAT masks to binary")
    parser.add_argument("--cvat", required=True,
                        help="Path to the unzipped CVAT export folder")
    parser.add_argument("--label", default=None,
                        help="Label class name to extract (default: first non-background class)")
    parser.add_argument("--out", default="masks",
                        help="Output directory for binary masks (default: masks/)")
    parser.add_argument("--tolerance", type=int, default=10,
                        help="Color match tolerance 0-255 (default: 10)")
    args = parser.parse_args()

    cvat_dir = Path(args.cvat)
    labelmap_path = cvat_dir / "labelmap.txt"
    seg_dir = cvat_dir / "SegmentationClass"

    if not labelmap_path.exists():
        sys.exit(f"labelmap.txt not found in {cvat_dir}")
    if not seg_dir.exists():
        sys.exit(f"SegmentationClass/ not found in {cvat_dir}")

    # Parse labelmap
    classes = parse_labelmap(labelmap_path)
    print("\nClasses found in labelmap:")
    for name, color in classes.items():
        print(f"  {name:30s} RGB{color}")

    # Pick target class
    non_bg = {k: v for k, v in classes.items() if k.lower() != "background"}
    if not non_bg:
        sys.exit("No non-background classes found in labelmap.txt")

    if args.label:
        if args.label not in classes:
            sys.exit(f"Label '{args.label}' not in labelmap. Available: {list(classes)}")
        target_name = args.label
    else:
        target_name = next(iter(non_bg))

    target_color = classes[target_name]
    print(f"\nExtracting class: '{target_name}'  color: RGB{target_color}")

    # Convert
    out_dir = Path(args.out)
    print(f"Writing binary masks to: {out_dir}/\n")
    n = convert_masks(seg_dir, out_dir, target_color, tolerance=args.tolerance)
    print(f"\nDone — converted {n} masks.")

    if n > 0:
        print(f"\nNext step:\n  python main.py --images images/ --masks {out_dir}/")


if __name__ == "__main__":
    main()
