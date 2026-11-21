"""Command-line dataset inspection (ADDED FILE).

Usage (from the repository root, venv active):
    python scripts/inspect_dataset.py cardd
    python scripts/inspect_dataset.py car_parts_and_damages
    python scripts/inspect_dataset.py cardd --root /other/path --samples 20

Outputs (all under reports/results/metrics/):
    <name>_inspection.json / .md       full report
    <name>_class_distribution_*.png    bar charts
    samples/<name>/<set>/*.png         images with annotations drawn
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

from src import config
from src.data.annotation_reader import index_images
from src.data.dataset_inspector import inspect_dataset
from src.data.visualize_annotations import plot_class_distribution, save_samples

DEFAULT_ROOTS = {"cardd": config.RAW_CARDD, "car_parts_and_damages": config.RAW_CAR_PARTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=list(DEFAULT_ROOTS), help="which dataset to inspect")
    ap.add_argument("--root", type=Path, help="override dataset folder")
    ap.add_argument("--samples", type=int, default=12, help="annotated sample images per annotation set")
    a = ap.parse_args()

    root = a.root or DEFAULT_ROOTS[a.dataset]
    try:
        rep = inspect_dataset(root, a.dataset)
    except FileNotFoundError as e:
        sys.exit(f"ERROR: {e}")

    idx = index_images(root)
    for s, st in zip(rep["_sets"], rep["annotation_sets"]):
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", st["source"]).strip("_") or "root"
        plot_class_distribution(st, config.METRICS_DIR / f"{a.dataset}_class_distribution_{slug}.png")
        save_samples(s, idx, config.METRICS_DIR / "samples" / a.dataset / slug, n=a.samples, seed=config.RANDOM_SEED)

    q = rep["image_quality"]
    print(f"\n=== {a.dataset} ===\nImage files: {rep['n_image_files_on_disk']} | corrupted: {q['n_corrupted']} | "
          f"exact-duplicate groups: {q['n_exact_duplicate_groups']} | near-duplicate groups: {q['n_near_duplicate_groups']}")
    print(f"Annotation sets found: {rep['n_annotation_sets_found']}")
    for st in rep["annotation_sets"]:
        print(f"  - {st['source']} [{st['format']}]: {st['n_annotations']} annotations, {len(st['annotations_per_class'])} classes")
    print(f"Unrecognised files: {len(rep['unrecognised_files'])}")
    print(f"Severity: {rep['severity_scan']['verdict']}")
    print(f"Pairing: {rep['pairing_scan']['images_with_both_part_and_damage']} images with both part+damage classes (name-hint based)")
    print(f"\nFull report: {config.METRICS_DIR / (a.dataset + '_inspection.md')}")


if __name__ == "__main__":
    main()
