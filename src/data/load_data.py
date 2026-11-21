"""Unified dataset loading entry point for the vehicle-image component.

``load_data.py`` is the file named in the root README.  It does not duplicate
the reader/inspector: it resolves the real on-disk layout and delegates to
``src.data.annotation_reader`` / ``src.data.dataset_inspector``.

Nothing here downloads or modifies data.
"""
from __future__ import annotations

from pathlib import Path

from src import config
from src.data.annotation_reader import AnnotationSet, discover_annotation_sets, index_images

DATASET_NAMES = ("cardd", "car_parts_and_damages")


def dataset_root(name: str) -> Path:
    """Resolved root folder for a dataset id (see ``config.DATASET_ROOTS``)."""
    return config.resolve_dataset_root(name)


def list_datasets() -> dict[str, Path]:
    return {name: dataset_root(name) for name in DATASET_NAMES}


def load_annotation_sets(name: str, root: Path | None = None) -> tuple[list[AnnotationSet], list, dict]:
    """Read every annotation set found under a dataset root.

    Returns ``(sets, unrecognised_files, image_index)``.  The image index maps
    a file name to all paths with that name (names repeat across packages).
    """
    root = Path(root or dataset_root(name))
    img_index = index_images(root)
    sets, unrecognised = discover_annotation_sets(root, img_index)
    return sets, unrecognised, img_index


def load_report(name: str, root: Path | None = None) -> dict:
    """Run the full inspector for a dataset and return the report dictionary."""
    from src.data.dataset_inspector import inspect_dataset

    return inspect_dataset(Path(root or dataset_root(name)), name)


def describe_datasets() -> dict:
    """Small, fast summary used by notebooks / scripts without hashing images."""
    out = {}
    for name in DATASET_NAMES:
        try:
            root = dataset_root(name)
        except FileNotFoundError as exc:
            out[name] = {"root": None, "error": str(exc)}
            continue
        sets, unrecognised, img_index = load_annotation_sets(name, root)
        out[name] = {
            "root": str(root),
            "n_image_files": sum(len(v) for v in img_index.values()),
            "n_annotation_sets": len(sets),
            "sets": [
                {
                    "source": s.source,
                    "format": s.fmt,
                    "role": s.role,
                    "n_images": len(s.images),
                    "n_annotations": len(s.anns),
                    "classes": s.categories,
                }
                for s in sets
            ],
            "n_unrecognised_files": len(unrecognised),
        }
    return out
