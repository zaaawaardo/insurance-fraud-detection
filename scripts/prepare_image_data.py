"""Build the YOLO-ready image datasets (Phase 3).

Usage (from the repository root, venv active):
    python scripts/prepare_image_data.py
    python scripts/prepare_image_data.py --copy          # copy images instead of symlinks
    python scripts/prepare_image_data.py --only cardd
    python scripts/prepare_image_data.py --only parts

What it does:
  * converts CarDD COCO annotations to YOLO labels (official train/val/test split);
  * converts the Supervisely part/damage packages to YOLO labels with a shared
    70/15/15 split so the 441 paired images stay together;
  * writes data.yaml + manifest.json for each dataset and a paired-image manifest.

Raw data is read-only. Outputs go to data/processed/images/ (git-ignored).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data.annotation_converter import build_all, build_cardd, build_car_parts_and_damages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=config.PROCESSED_IMAGES, help="output root (default: data/processed/images)")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking them")
    ap.add_argument("--only", choices=["cardd", "parts", "all"], default="all")
    a = ap.parse_args()

    if a.only == "cardd":
        summary = {"datasets": {}}
        b = build_cardd(a.out, copy=a.copy)
        summary["datasets"][b.name] = b.__dict__
    elif a.only == "parts":
        summary = {"datasets": {}}
        parts, damages, paired = build_car_parts_and_damages(a.out, copy=a.copy)
        summary["datasets"][parts.name] = parts.__dict__
        summary["datasets"][damages.name] = damages.__dict__
        summary["n_paired_images"] = paired["n_paired_images"]
    else:
        summary = build_all(a.out, copy=a.copy)

    print(f"\nProcessed image data: {Path(a.out).resolve()}")
    for name, d in summary["datasets"].items():
        print(f"\n[{name}] role={d['role']} images={d['n_images']} boxes={d['n_boxes']} classes={len(d['classes'])}")
        print(f"  splits: {d['splits']}")
        if d.get("missing_images"):
            print(f"  WARNING: {len(d['missing_images'])} images not found on disk")
        if d.get("missing_geometry"):
            print(f"  WARNING: {d['missing_geometry']} annotations had unusable geometry")
    if "n_paired_images" in summary:
        print(f"\nPaired part+damage images kept in the same split: {summary['n_paired_images']}")


if __name__ == "__main__":
    main()
