"""Car Parts and Car Damages loader (Phase 2: inspection only).

Key question this answers: do any images carry BOTH part and damage annotations?
See report['pairing_scan'] and report['severity_scan'].
"""
from pathlib import Path

from src import config
from src.data.dataset_inspector import inspect_dataset


def inspect_car_parts(root: Path = config.RAW_CAR_PARTS) -> dict:
    return inspect_dataset(root, "car_parts_and_damages")
