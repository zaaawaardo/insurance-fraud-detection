"""CarDD loader (Phase 2: inspection only).

Nothing is assumed about CarDD's folder layout: we discover it.
Conversion to YOLO format happens in Phase 3 (annotation_converter.py) AFTER the real format is known.
"""
from pathlib import Path

from src import config
from src.data.dataset_inspector import inspect_dataset


def inspect_cardd(root: Path = config.RAW_CARDD) -> dict:
    return inspect_dataset(root, "cardd")
