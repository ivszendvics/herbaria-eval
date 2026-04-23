#!/usr/bin/env python3
"""Download pre-trained model checkpoints needed by the evaluation pipeline.

Usage:
    python download_models.py              # download all models
    python download_models.py --model mobile_sam
    python download_models.py --model east
"""

import argparse
from pathlib import Path

from utils import download_file, ensure_dir

MODEL_URLS = {
    "mobile_sam": {
        "url": "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
        "dest": "models/mobile_sam.pt",
        "desc": "MobileSAM checkpoint (~40 MB)",
    },
    "east": {
        "url": "https://github.com/oyyd/frozen_east_text_detection.pb/raw/master/frozen_east_text_detection.pb",
        "dest": "models/frozen_east_text_detection.pb",
        "desc": "EAST text detector (~90 MB)",
    },
}


def download_model(name: str) -> None:
    if name not in MODEL_URLS:
        print(f"Unknown model: {name}. Available: {list(MODEL_URLS)}")
        return
    info = MODEL_URLS[name]
    download_file(info["url"], info["dest"], desc=info["desc"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model checkpoints")
    parser.add_argument(
        "--model",
        choices=list(MODEL_URLS.keys()) + ["all"],
        default="all",
        help="Which model to download (default: all)",
    )
    args = parser.parse_args()

    ensure_dir("models")

    targets = list(MODEL_URLS.keys()) if args.model == "all" else [args.model]
    for name in targets:
        download_model(name)


if __name__ == "__main__":
    main()
