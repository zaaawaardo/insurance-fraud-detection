"""Package the project and datasets for Google Colab / Kaggle transfer.

The raw image datasets (~9 GB) must not be committed to Git.  This script creates
two ZIP files in the repository root:

* ``image_datasets.zip`` - only what the image pipeline needs:
  ``CarDD_release/CarDD_COCO`` plus the part/damage ``File1`` packages.
  Auxiliary ``masks_*`` folders, ``CarDD_SOD`` and macOS junk are excluded.
  Images are stored without recompression (ZIP_STORED) so the archive is fast.
* ``insurance-fraud-detection-code.zip`` - the code, notebooks, docs and small
  reports, excluding ``data/raw``, ``data/processed``, ``.venv``, ``.git`` and
  caches.

Usage (from the repository root, venv active)::

    python scripts/package_datasets.py
    python scripts/package_datasets.py --dataset-only
    python scripts/package_datasets.py --code-only
    python scripts/package_datasets.py --out-dir ~/Drive/insurance-fraud-detection
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "vehicle_images"

DATASET_DIRS = (
    Path("CarDD_release/CarDD_COCO"),
    Path("Car parts and car damages dataset/Car parts dataset"),
    Path("Car parts and car damages dataset/Car damages dataset"),
)
DATASET_EXCLUDE_DIRS = {"masks_human", "masks_machine", "__MACOSX", "__pycache__"}
DATASET_EXCLUDE_NAMES = {"@PaxHeader", ".DS_Store"}

CODE_EXCLUDE_DIRS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
    "raw", "processed", "samples", "runs",
}
CODE_EXCLUDE_NAMES = {
    "image_datasets.zip", "insurance-fraud-detection-code.zip", ".DS_Store",
}
CODE_EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def _human_gb(path: Path) -> str:
    return f"{path.stat().st_size / 1e9:.2f} GB"


def package_datasets(out: Path) -> Path:
    """Create the dataset ZIP. Raises FileNotFoundError if a raw package is missing."""
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Raw dataset root not found: {DATASET_ROOT}")

    files: list[tuple[Path, str]] = []
    for rel in DATASET_DIRS:
        base = DATASET_ROOT / rel
        if not base.exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {base}\n"
                "Expected CarDD_release/CarDD_COCO and both part/damage File1 packages."
            )
        for root, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in DATASET_EXCLUDE_DIRS]
            for name in names:
                if name in DATASET_EXCLUDE_NAMES:
                    continue
                p = Path(root) / name
                files.append((p, p.relative_to(DATASET_ROOT).as_posix()))

    print(f"[datasets] adding {len(files)} files from {len(DATASET_DIRS)} folders")
    started = time.time()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, (path, arcname) in enumerate(files, 1):
            zf.write(path, arcname)
            if i % 2000 == 0:
                print(f"[datasets] {i}/{len(files)} files, {_human_gb(out)}")
    print(f"[datasets] wrote {out} ({_human_gb(out)}) in {time.time() - started:.1f}s")
    return out


def package_code(out: Path) -> Path:
    """Create the code ZIP, skipping heavy/generated directories."""
    files: list[tuple[Path, str]] = []
    for dirpath, dirs, names in os.walk(PROJECT_ROOT):
        rel_dir = Path(dirpath).relative_to(PROJECT_ROOT)
        if rel_dir.parts and rel_dir.parts[0] in CODE_EXCLUDE_DIRS:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in CODE_EXCLUDE_DIRS]
        for name in names:
            p = Path(dirpath) / name
            if name in CODE_EXCLUDE_NAMES or p.suffix in CODE_EXCLUDE_SUFFIXES:
                continue
            files.append((p, p.relative_to(PROJECT_ROOT).as_posix()))

    print(f"[code] adding {len(files)} files")
    started = time.time()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as zf:
        for path, arcname in sorted(files, key=lambda item: item[1]):
            zf.write(path, arcname)
    print(f"[code] wrote {out} ({out.stat().st_size / 1e6:.2f} MB) in {time.time() - started:.1f}s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT,
                    help="where to write the ZIPs (default: repository root)")
    ap.add_argument("--dataset-only", action="store_true", help="only create image_datasets.zip")
    ap.add_argument("--code-only", action="store_true", help="only create the code ZIP")
    a = ap.parse_args()
    if a.dataset_only and a.code_only:
        sys.exit("Choose at most one of --dataset-only / --code-only")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    if not a.code_only:
        package_datasets(a.out_dir / "image_datasets.zip")
    if not a.dataset_only:
        package_code(a.out_dir / "insurance-fraud-detection-code.zip")


if __name__ == "__main__":
    main()
