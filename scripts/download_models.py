#!/usr/bin/env python3
"""
Download pre-trained model weights for SVAP.
Run: python scripts/download_models.py
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = {
    "yolov8n.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        "size_mb": 6.2,
        "description": "YOLOv8 Nano - Object Detection",
    },
    "yolov8n-seg.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-seg.pt",
        "size_mb": 6.7,
        "description": "YOLOv8 Nano - Instance Segmentation",
    },
    "yolov8s.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
        "size_mb": 21.5,
        "description": "YOLOv8 Small - Object Detection (higher accuracy)",
    },
}


def download_file(url: str, dest: Path) -> bool:
    """Download a file with progress display."""
    try:
        print(f"  Downloading {dest.name} ...", end=" ", flush=True)

        def _progress(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(100, block_num * block_size * 100 // total_size)
                print(f"\r  Downloading {dest.name} ... {pct}%", end="", flush=True)

        urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
        print(" Done")
        return True
    except Exception as e:
        print(f" FAILED: {e}")
        return False


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("  SVAP Model Downloader")
    print("=" * 55)
    print(f"  Target directory: {MODELS_DIR}\n")

    # Choose which models to fetch
    if "--all" in sys.argv:
        selected = list(MODELS.keys())
    else:
        # Default: just the nano models
        selected = ["yolov8n.pt", "yolov8n-seg.pt"]

    success = 0
    skipped = 0

    for name in selected:
        info = MODELS[name]
        dest = MODELS_DIR / name

        if dest.exists():
            print(f"  [SKIP] {name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
            skipped += 1
            continue

        print(f"\n  [{info['description']}]")
        print(f"  URL : {info['url']}")
        print(f"  Size: ~{info['size_mb']} MB")

        if download_file(info["url"], dest):
            success += 1

    print(f"\n{'=' * 55}")
    print(f"  Downloaded: {success}  |  Skipped: {skipped}  |  Total: {len(selected)}")
    print(f"{'=' * 55}")

    # Remind about InsightFace and MediaPipe (auto-downloaded on first use)
    print("\nNote: InsightFace (buffalo_l) and MediaPipe models are")
    print("      downloaded automatically on first use.\n")


if __name__ == "__main__":
    main()
