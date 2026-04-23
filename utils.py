"""Shared utilities: device selection, directory helpers, downloads."""

import os
import sys
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device(preference: str = "auto") -> str:
    """Return a torch device string honouring user preference.

    "auto" picks CUDA > MPS > CPU in that priority order.
    """
    if preference != "auto":
        return preference

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# File download
# ---------------------------------------------------------------------------

def download_file(url: str, dest: str | Path, desc: str = "") -> Path:
    """Download *url* to *dest* with a tqdm progress bar.

    Skips download if file already exists.
    """
    import requests
    from tqdm import tqdm

    dest = Path(dest)
    if dest.exists():
        print(f"[download] Already exists: {dest}")
        return dest

    ensure_dir(dest.parent)
    label = desc or dest.name
    print(f"[download] {label} → {dest}")

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=label
        ) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
    return dest


# ---------------------------------------------------------------------------
# Mask resize
# ---------------------------------------------------------------------------

def resize_mask(mask, target_h: int, target_w: int):
    """Nearest-neighbour resize of a binary mask preserving {0,1} values."""
    import cv2

    return cv2.resize(
        mask.astype("uint8"), (target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def print_section(title: str, width: int = 60) -> None:
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)
