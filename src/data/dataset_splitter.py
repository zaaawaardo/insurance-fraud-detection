"""Reproducible dataset splits with leakage control.

Rules implemented here:
* seed 42 (``config.RANDOM_SEED``) and 70/15/15 ratios by default;
* CarDD keeps its official train/val/test split (already provided by the dataset);
* every image name is assigned by a *canonical group key* (the file name), so the
  441 byte-identical images that appear in both the part package and the damage
  package always land in the same split;
* an overlap check rejects accidental leakage.

This module only computes assignments.  Writing files is done by
``src/data/annotation_converter.py``.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from src.config import RANDOM_SEED, SPLIT_RATIOS


def canonical_group_key(name: str) -> str:
    """Group key used to keep duplicated/paired images together (file name only)."""
    return Path(name).name.lower()


def grouped_split(names: list[str], ratios: tuple[float, float, float] = SPLIT_RATIOS,
                  seed: int = RANDOM_SEED) -> dict[str, list[str]]:
    """Split names into train/val/test, keeping identical/paired names together.

    Returns ``{"train": [...], "val": [...], "test": [...]}``.  Groups are
    assigned greedily to whichever split is furthest below its target size,
    which keeps the split sizes close to the requested ratios even when group
    sizes differ.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    groups: dict[str, list[str]] = defaultdict(list)
    for n in sorted(set(names)):
        groups[canonical_group_key(n)].append(n)
    if len(groups) < 3:
        raise ValueError("Need at least 3 distinct image groups to build train/val/test")

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    target = {s: len(keys) * r for s, r in zip(("train", "val", "test"), ratios)}
    assigned = {s: 0 for s in target}
    out: dict[str, list[str]] = {s: [] for s in target}
    for key in keys:
        # choose the split with the largest remaining deficit
        split = max(target, key=lambda s: target[s] - assigned[s])
        out[split].extend(groups[key])
        assigned[split] += 1
    for s in out:
        out[s] = sorted(out[s])
    return out


def split_lookup(splits: dict[str, list[str]]) -> dict[str, str]:
    """Flatten a split dictionary into ``name -> split``."""
    return {name: split for split, names in splits.items() for name in names}


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    """Raise ``ValueError`` if any image name occurs in more than one split."""
    seen: dict[str, str] = {}
    for split, names in splits.items():
        for n in names:
            key = canonical_group_key(n)
            if key in seen and seen[key] != split:
                raise ValueError(f"Leakage: '{n}' is in both '{seen[key]}' and '{split}'")
            seen[key] = split


def cardd_official_splits(cardd_root: Path) -> dict[str, list[str]]:
    """Read CarDD's provided COCO splits (train2017 / val2017 / test2017)."""
    ann_dir = Path(cardd_root) / "annotations"
    out: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        path = ann_dir / f"instances_{split}2017.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing CarDD annotation file: {path}")
        data = json.loads(path.read_text())
        out[split] = sorted(Path(i["file_name"]).name for i in data.get("images", []))
    assert_disjoint(out)
    return out


def split_counts(splits: dict[str, list[str]]) -> dict[str, int]:
    return {s: len(n) for s, n in splits.items()}
