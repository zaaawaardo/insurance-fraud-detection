"""Convert the inspected annotations into YOLO/Ultralytics datasets.

Only formats that are actually present are converted (COCO for CarDD,
Supervisely JSON for the part/damage packages).  The raw datasets are never
modified; images are symlinked by default so ~9 GB of data is not duplicated.

Output layout (per model)::

    data/processed/images/<dataset>/
        data.yaml
        manifest.json
        train/images/<image>   (symlink or copy)
        train/labels/<stem>.txt
        val/...
        test/...

YOLO label line: ``class_id cx cy w h`` with all coordinates normalised to [0, 1].
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from src import config
from src.data.annotation_reader import discover_annotation_sets, index_images, read_coco
from src.data.dataset_splitter import (
    assert_disjoint,
    cardd_official_splits,
    grouped_split,
    split_counts,
    split_lookup,
)


# ----------------------------------------------------------------------------- geometry
def bbox_to_yolo(bbox: list[float], width: int | float, height: int | float) -> tuple[float, float, float, float]:
    """Convert pixel ``[x1, y1, x2, y2]`` to normalised ``(cx, cy, w, h)``."""
    if not width or not height:
        raise ValueError("Image width/height are required to normalise a bbox")
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, x2 = max(0.0, x1), min(float(width), x2)
    y1, y2 = max(0.0, y1), min(float(height), y2)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        raise ValueError(f"Degenerate bbox {bbox} for image {width}x{height}")
    return (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, w / width, h / height


def labels_for_image(anns: list, classes: list[str], size: tuple[int | None, int | None],
                     skip_invalid: bool = True) -> list[str]:
    """Build YOLO label lines for all annotations of one image.

    Degenerate boxes (zero width/height, e.g. a polygon drawn as a line) are
    skipped by default; the caller reports how many were dropped.
    """
    width, height = size
    index = {c: i for i, c in enumerate(classes)}
    lines = []
    for a in anns:
        if a.category not in index or not a.bbox:
            continue
        try:
            cx, cy, w, h = bbox_to_yolo(a.bbox, width, height)
        except ValueError:
            if skip_invalid:
                continue
            raise
        lines.append(f"{index[a.category]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


# ----------------------------------------------------------------------------- files
def _link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        # relative symlink keeps the processed tree portable on the same machine
        dst.symlink_to(Path(src).resolve())


def _image_size(name: str, sizes: dict, img_index: dict, package_dir: Path | None = None) -> tuple:
    size = sizes.get(name) or (None, None)
    if size[0] and size[1]:
        return size
    candidates = [p for p in img_index.get(name, []) if package_dir is None or package_dir in p.parents]
    if candidates:
        from PIL import Image
        with Image.open(candidates[0]) as im:
            return im.size
    return size


@dataclass
class DatasetBuild:
    name: str
    root: str
    classes: list[str]
    role: str
    splits: dict[str, int]
    n_images: int
    n_labels: int
    n_boxes: int
    boxes_per_class: dict[str, int] = field(default_factory=dict)
    missing_images: list[str] = field(default_factory=list)
    missing_geometry: int = 0
    sources: list[str] = field(default_factory=list)


def _build_from_sets(name: str, sets: list, split_map: dict[str, str], out_root: Path,
                     img_index: dict, copy: bool) -> DatasetBuild:
    """Write one Ultralytics dataset from normalised AnnotationSets."""
    classes: list[str] = []
    for s in sets:
        for c in s.categories:
            if c not in classes:
                classes.append(c)
    if not classes:
        raise ValueError(f"No classes found for dataset '{name}'")
    class_index = {c: i for i, c in enumerate(classes)}

    root = out_root / name
    for split in ("train", "val", "test"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {split: {"images": 0, "labels": 0, "boxes": 0} for split in ("train", "val", "test")}
    boxes_per_class = {c: 0 for c in classes}
    missing_images, missing_geometry = [], 0
    seen_images: set[str] = set()

    for s in sets:
        pkg = Path(s.meta.get("package_dir", "")) if s.meta.get("package_dir") else None
        pkg_index = ({n: [p for p in ps if pkg in p.parents] for n, ps in img_index.items()} if pkg else img_index)
        by_image: dict[str, list] = {}
        for a in s.anns:
            by_image.setdefault(a.image, []).append(a)
        for image_name, anns in by_image.items():
            if image_name in seen_images:
                continue
            seen_images.add(image_name)
            split = split_map.get(image_name)
            if split is None:
                # should not happen; fail loudly rather than silently dropping data
                raise KeyError(f"Image '{image_name}' has no split assignment")
            srcs = pkg_index.get(image_name) or img_index.get(image_name)
            if not srcs:
                missing_images.append(image_name)
                continue
            size = _image_size(image_name, s.images, pkg_index, pkg)
            try:
                lines = labels_for_image(anns, classes, size)
            except ValueError:
                missing_geometry += 1
                continue
            usable = [a for a in anns if a.category in class_index and a.bbox]
            missing_geometry += max(0, len(usable) - len(lines))
            _link_or_copy(srcs[0], root / split / "images" / image_name, copy)
            (root / split / "labels" / f"{Path(image_name).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[split]["images"] += 1
            counts[split]["labels"] += 1
            counts[split]["boxes"] += len(lines)
            for a in anns:
                if a.category in boxes_per_class and a.bbox:
                    boxes_per_class[a.category] += 1

    _write_yaml(root, classes)
    build = DatasetBuild(
        name=name, root=str(root), classes=classes, role=sets[0].role if sets else "unknown",
        splits={k: v["images"] for k, v in counts.items()},
        n_images=sum(v["images"] for v in counts.values()),
        n_labels=sum(v["labels"] for v in counts.values()),
        n_boxes=sum(v["boxes"] for v in counts.values()),
        boxes_per_class=boxes_per_class, missing_images=missing_images,
        missing_geometry=missing_geometry, sources=[s.source for s in sets],
    )
    (root / "manifest.json").write_text(json.dumps(asdict(build), indent=2))
    return build


def _write_yaml(root: Path, classes: list[str]) -> None:
    data = {
        "path": str(Path(root).resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": {i: c for i, c in enumerate(classes)},
    }
    (Path(root) / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


# ----------------------------------------------------------------------------- CarDD
def build_cardd(out_root: Path = config.PROCESSED_IMAGES, cardd_root: Path | None = None,
                copy: bool = False) -> DatasetBuild:
    """COCO -> YOLO. Uses CarDD's official train/val/test split."""
    cardd_root = Path(cardd_root or config.RAW_CARDD)
    ann_dir = cardd_root / "annotations"
    img_index = index_images(cardd_root)
    sets, split_map = [], {}
    for split in ("train", "val", "test"):
        path = ann_dir / f"instances_{split}2017.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing CarDD annotation file: {path}")
        s = read_coco(json.loads(path.read_text()), f"annotations/{path.name}")
        sets.append(s)
        for name in s.images:
            split_map[name] = split
    assert_disjoint({split: [n for n, sp in split_map.items() if sp == split] for split in ("train", "val", "test")})
    return _build_from_sets("cardd", sets, split_map, Path(out_root), img_index, copy)


# ----------------------------------------------------------------------------- Car parts / damages
def build_car_parts_and_damages(out_root: Path = config.PROCESSED_IMAGES,
                                parts_root: Path | None = None,
                                copy: bool = False) -> tuple[DatasetBuild, DatasetBuild, dict]:
    """Build a part detector and a damage detector from the Supervisely packages.

    The 441 images present in both packages get the *same* split assignment.
    Returns ``(parts_build, damages_build, paired_manifest)``.
    """
    parts_root = Path(parts_root or config.RAW_CAR_PARTS)
    img_index = index_images(parts_root)
    sets, _ = discover_annotation_sets(parts_root, img_index)
    if not sets:
        raise FileNotFoundError(f"No annotation sets found under {parts_root}")

    all_names = sorted({a.image for s in sets for a in s.anns})
    splits = grouped_split(all_names, seed=config.RANDOM_SEED)
    split_map = split_lookup(splits)

    part_sets = [s for s in sets if s.role == "part"]
    damage_sets = [s for s in sets if s.role == "damage"]
    if not part_sets or not damage_sets:
        raise RuntimeError("Could not identify both a part set and a damage set from class names; "
                           "check src/config.py CATEGORY_KIND_OVERRIDES and the inspection report.")

    parts_build = _build_from_sets("car_parts", part_sets, split_map, Path(out_root), img_index, copy)
    damages_build = _build_from_sets("car_damages_extra", damage_sets, split_map, Path(out_root), img_index, copy)

    parts_by_image: dict[str, set] = {}
    damages_by_image: dict[str, set] = {}
    for s in part_sets:
        for a in s.anns:
            parts_by_image.setdefault(a.image, set()).add(a.category)
    for s in damage_sets:
        for a in s.anns:
            damages_by_image.setdefault(a.image, set()).add(a.category)

    paired = {
        "note": ("Images that appear in BOTH the part package and the damage package. "
                 "File names are identical and bytes were verified identical during inspection. "
                 "Split assignment is shared so paired images never leak across splits."),
        "seed": config.RANDOM_SEED,
        "n_paired_images": len(set(parts_by_image) & set(damages_by_image)),
        "images": [
            {
                "image": name,
                "split": split_map.get(name),
                "part_classes": sorted(parts_by_image.get(name, [])),
                "damage_classes": sorted(damages_by_image.get(name, [])),
            }
            for name in sorted(set(parts_by_image) & set(damages_by_image))
        ],
    }
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "paired_images.json").write_text(json.dumps(paired, indent=2))
    return parts_build, damages_build, paired


# ----------------------------------------------------------------------------- all
def build_all(out_root: Path = config.PROCESSED_IMAGES, copy: bool = False,
              include_cardd: bool = True, include_parts: bool = True) -> dict:
    """Build every image dataset and write a combined summary manifest."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict = {"seed": config.RANDOM_SEED, "ratios": config.SPLIT_RATIOS, "datasets": {}}
    if include_cardd:
        b = build_cardd(out_root, copy=copy)
        summary["datasets"][b.name] = asdict(b)
    if include_parts:
        parts, damages, paired = build_car_parts_and_damages(out_root, copy=copy)
        summary["datasets"][parts.name] = asdict(parts)
        summary["datasets"][damages.name] = asdict(damages)
        summary["n_paired_images"] = paired["n_paired_images"]
    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2))
    return summary
