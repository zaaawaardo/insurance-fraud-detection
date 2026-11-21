"""Format-agnostic annotation reader.

We were told NOT to assume the downloaded folder layout or annotation format.
This module *discovers* what is on disk and normalises it into one simple
structure (`AnnotationSet`) so the same inspection code works for COCO JSON,
Supervisely JSON, YOLO txt, Pascal-VOC XML, LabelMe JSON and CVAT XML.

Nothing here converts or modifies data. It only reads.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.config import IMAGE_EXTENSIONS

# Object keys that are part of the Supervisely schema (everything else is
# reported so a human can see whether it might contain severity information).
_SUPERVISELY_STANDARD_KEYS = {
    "id", "classId", "classTitle", "description", "geometryType", "labelerLogin",
    "createdAt", "updatedAt", "tags", "points", "bitmap", "shape",
}


@dataclass
class Ann:
    """One annotated object, normalised to pixel coordinates."""
    image: str                       # image file name as written in the annotation
    category: str
    bbox: list | None = None         # [x1, y1, x2, y2] in pixels
    polygons: list = field(default_factory=list)  # list of flat [x1, y1, x2, y2, ...]
    extra_keys: list = field(default_factory=list)  # non-standard keys found (could hold severity!)
    tags: list = field(default_factory=list)        # tag dicts/strings found on the object


@dataclass
class AnnotationSet:
    fmt: str                         # coco | supervisely | labelme | voc | cvat | yolo
    source: str                      # file or directory the annotations came from (relative)
    images: dict                     # image file name -> (width, height) or (None, None)
    anns: list
    categories: list                 # all declared class names (even if unused)
    notes: list = field(default_factory=list)
    role: str = "unknown"            # part | damage | mixed | unknown (name-hint based)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def classify_category(name: str) -> str:
    """Heuristic: 'part' | 'damage' | 'ambiguous' | 'unknown'.

    Only a SUGGESTION - the inspection report prints every decision so a human
    can confirm it and correct it via ``config.CATEGORY_KIND_OVERRIDES``.
    """
    from src import config

    n = str(name).lower()
    if n in config.CATEGORY_KIND_OVERRIDES:
        return config.CATEGORY_KIND_OVERRIDES[n]
    is_d = any(h in n for h in config.DAMAGE_NAME_HINTS)
    is_p = any(h in n for h in config.PART_NAME_HINTS)
    if is_d and is_p:
        return "ambiguous"
    return "damage" if is_d else "part" if is_p else "unknown"


def infer_set_role(categories: list) -> str:
    """Infer whether an annotation set describes parts, damage, or both."""
    kinds = Counter(classify_category(c) for c in categories)
    parts, damage = kinds.get("part", 0), kinds.get("damage", 0)
    if parts and damage:
        return "mixed"
    if damage >= parts and damage:
        return "damage"
    if parts:
        return "part"
    return "unknown"


# ----------------------------------------------------------------------------- images
def index_images(root: Path, exclude_dirs: set[str] | None = None) -> dict:
    """Map image file name -> list of paths (names repeat across sub-folders).

    Auxiliary mask folders are skipped: they are not vehicle photos and would
    otherwise inflate counts and duplicate statistics.  Pass ``exclude_dirs=set()``
    to include them.
    """
    from src.config import MASK_DIR_NAMES

    excluded = MASK_DIR_NAMES if exclude_dirs is None else exclude_dirs
    idx = defaultdict(list)
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if any(part.lower() in excluded for part in p.parts):
            continue
        idx[p.name].append(p)
    return idx


# ----------------------------------------------------------------------------- COCO
def read_coco(data: dict, source: str) -> AnnotationSet:
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    imgs = {i["id"]: i for i in data.get("images", [])}
    images = {Path(i["file_name"]).name: (i.get("width"), i.get("height")) for i in imgs.values()}
    standard = {"id", "image_id", "category_id", "segmentation", "area", "bbox", "iscrowd"}
    anns, notes, orphan, rle = [], [], 0, 0
    for a in data.get("annotations", []):
        img = imgs.get(a.get("image_id"))
        if img is None:
            orphan += 1
            continue
        bbox = None
        if a.get("bbox") and len(a["bbox"]) == 4:
            x, y, w, h = a["bbox"]
            bbox = [x, y, x + w, y + h]          # COCO bbox is [x, y, width, height]
        polys = []
        seg = a.get("segmentation")
        if isinstance(seg, list):
            polys = [p for p in seg if isinstance(p, list) and len(p) >= 6]
        elif isinstance(seg, dict):
            rle += 1                              # RLE masks are counted but not drawn
        anns.append(Ann(Path(img["file_name"]).name, cats.get(a.get("category_id"), f"unknown_id_{a.get('category_id')}"),
                        bbox, polys, [k for k in a if k not in standard]))
    if orphan:
        notes.append(f"{orphan} annotations reference image ids missing from 'images'.")
    if rle:
        notes.append(f"{rle} annotations use RLE masks (counted, not drawn).")
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("coco", source, images, anns, list(cats.values()), notes,
                         role=infer_set_role(used), meta={"declared_classes": list(cats.values())})


# ----------------------------------------------------------------------------- Supervisely
def _supervisely_meta(package_dir: Path) -> dict:
    meta_path = Path(package_dir) / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return {}


def _tag_names(tags) -> list:
    out = []
    for t in tags or []:
        if isinstance(t, dict):
            name = t.get("name") or t.get("key") or ""
            value = t.get("value")
            out.append(f"{name}={value}" if value not in (None, "") else str(name))
        else:
            out.append(str(t))
    return [x for x in out if x]


def read_supervisely(paths: list, source: str, package_dir: Path) -> AnnotationSet:
    """Read Supervisely JSON projects (one JSON file per image).

    Supervisely stores polygons as ``points.exterior``; rectangles use two
    corner points in the same field.  The image name is the annotation file
    name without the trailing ``.json`` because the JSON itself has no path.
    """
    meta = _supervisely_meta(package_dir)
    declared = [c.get("title") for c in meta.get("classes", []) if c.get("title")]
    images, anns, cats, notes = {}, [], set(declared), []
    for p in paths:
        try:
            d = json.loads(Path(p).read_text())
        except Exception as e:
            notes.append(f"Unreadable annotation {Path(p).name}: {e}")
            continue
        name = Path(p).name[:-5] if Path(p).name.lower().endswith(".json") else Path(p).name
        size = d.get("size") or {}
        images[name] = (size.get("width"), size.get("height"))
        for o in d.get("objects", []) or []:
            pts = (o.get("points") or {}).get("exterior") or []
            flat = [float(c) for pt in pts for c in pt]
            polys = [flat] if o.get("geometryType") == "polygon" and len(flat) >= 6 else []
            bbox = None
            if len(flat) >= 4:
                xs, ys = flat[0::2], flat[1::2]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            label = o.get("classTitle") or f"class_{o.get('classId')}"
            cats.add(label)
            anns.append(Ann(
                name, label, bbox, polys,
                [k for k in o if k not in _SUPERVISELY_STANDARD_KEYS],
                _tag_names(o.get("tags")) + _tag_names(d.get("tags")),
            ))
    ordered = [c for c in declared if c in cats] + sorted(cats - set(declared))
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("supervisely", source, images, anns, ordered, notes,
                         role=infer_set_role(used),
                         meta={"package_dir": str(package_dir), "declared_classes": declared,
                               "description": meta.get("description", ""),
                               "tags": _tag_names(meta.get("tags"))})


# ----------------------------------------------------------------------------- LabelMe
def read_labelme(paths: list, source: str) -> AnnotationSet:
    images, anns, cats = {}, [], set()
    for p in paths:
        d = json.loads(Path(p).read_text())
        name = Path(d.get("imagePath", Path(p).stem)).name
        images[name] = (d.get("imageWidth"), d.get("imageHeight"))
        for s in d.get("shapes", []):
            pts = s.get("points", [])
            flat = [c for pt in pts for c in pt]
            xs, ys = flat[0::2], flat[1::2]
            bbox = [min(xs), min(ys), max(xs), max(ys)] if pts else None
            polys = [flat] if s.get("shape_type") in (None, "polygon") and len(pts) >= 3 else []
            cats.add(s.get("label"))
            anns.append(Ann(name, str(s.get("label")), bbox, polys,
                            [k for k in s if k not in {"label", "points", "shape_type", "group_id", "flags", "description"}],
                            _tag_names(s.get("flags"))))
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("labelme", source, images, anns, sorted(map(str, cats)),
                         role=infer_set_role(used))


# ----------------------------------------------------------------------------- Pascal VOC
def read_voc(paths: list, source: str) -> AnnotationSet:
    images, anns, cats = {}, [], set()
    for p in paths:
        root = ET.parse(p).getroot()
        name = Path(root.findtext("filename") or Path(p).stem).name
        size = root.find("size")
        images[name] = (int(float(size.findtext("width"))), int(float(size.findtext("height")))) if size is not None else (None, None)
        for o in root.findall("object"):
            label = o.findtext("name")
            bb = o.find("bndbox")
            bbox = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")] if bb is not None else None
            cats.add(label)
            anns.append(Ann(name, label, bbox, [], [c.tag for c in o if c.tag not in {"name", "bndbox", "pose", "truncated", "difficult", "occluded"}]))
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("voc", source, images, anns, sorted(cats), role=infer_set_role(used))


# ----------------------------------------------------------------------------- CVAT XML
def read_cvat(path: Path, source: str) -> AnnotationSet:
    root = ET.parse(path).getroot()
    cats = [l.findtext("name") for l in root.iter("label")]
    images, anns = {}, []
    for im in root.findall("image"):
        name = Path(im.get("name")).name
        images[name] = (int(im.get("width")), int(im.get("height")))
        for el in im:
            label = el.get("label")
            if label is None:
                continue
            if el.tag == "box":
                bbox = [float(el.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
                anns.append(Ann(name, label, bbox, [], [a.get("name") for a in el.findall("attribute")]))
            elif el.tag == "polygon":
                flat = [float(c) for pt in el.get("points").split(";") for c in pt.split(",")]
                xs, ys = flat[0::2], flat[1::2]
                anns.append(Ann(name, label, [min(xs), min(ys), max(xs), max(ys)], [flat], [a.get("name") for a in el.findall("attribute")]))
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("cvat", source, images, anns, cats, role=infer_set_role(used))


# ----------------------------------------------------------------------------- YOLO txt
def _yolo_class_names(root: Path):
    for name in ("data.yaml", "dataset.yaml", "data.yml"):
        for p in Path(root).rglob(name):
            try:
                names = yaml.safe_load(p.read_text()).get("names")
                if isinstance(names, dict):
                    return [names[k] for k in sorted(names)]
                if isinstance(names, list):
                    return names
            except Exception:
                pass
    for pat in ("classes.txt", "*.names"):
        for p in Path(root).rglob(pat):
            return [l.strip() for l in p.read_text().splitlines() if l.strip()]
    return None


def read_yolo(txt_paths: list, source: str, root: Path, img_index: dict) -> AnnotationSet:
    from PIL import Image
    names = _yolo_class_names(root)
    notes = [] if names else ["No data.yaml / classes.txt / *.names found: classes are shown as class_<id>."]
    stem_index = {Path(n).stem: ps[0] for n, ps in img_index.items()}
    images, anns, no_img = {}, [], 0
    for p in txt_paths:
        img_path = stem_index.get(Path(p).stem)
        if img_path is None:
            no_img += 1
            size, name = (None, None), Path(p).stem
        else:
            with Image.open(img_path) as im:
                size, name = im.size, img_path.name
        images[name] = size
        for line in Path(p).read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            cid, vals = int(float(t[0])), [float(v) for v in t[1:]]
            label = names[cid] if names and cid < len(names) else f"class_{cid}"
            W, H = size
            bbox, polys = None, []
            if W:
                if len(vals) == 4:                       # detection: cx cy w h (normalised)
                    cx, cy, w, h = vals
                    bbox = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                elif len(vals) % 2 == 0:                 # segmentation: x1 y1 x2 y2 ... (normalised)
                    flat = [v * (W if i % 2 == 0 else H) for i, v in enumerate(vals)]
                    xs, ys = flat[0::2], flat[1::2]
                    bbox, polys = [min(xs), min(ys), max(xs), max(ys)], [flat]
            anns.append(Ann(name, label, bbox, polys))
    if no_img:
        notes.append(f"{no_img} label files have no matching image (by file stem) - geometry skipped for them.")
    used = list(dict.fromkeys(a.category for a in anns))
    return AnnotationSet("yolo", source, images, anns, names or sorted({a.category for a in anns}), notes,
                         role=infer_set_role(used))


# ----------------------------------------------------------------------------- discovery
def _looks_like_yolo(p: Path) -> bool:
    try:
        with open(p) as f:
            for _ in range(5):
                line = f.readline()
                if not line:
                    break
                t = line.split()
                if not t:
                    continue
                [float(x) for x in t]
                return len(t) >= 5 and float(t[0]).is_integer()
    except Exception:
        return False
    return False


def discover_annotation_sets(root: Path, img_index: dict):
    """Walk `root` and return (list[AnnotationSet], list[(path, reason)] of unrecognised files)."""
    root = Path(root)
    sets, unrecognised = [], []
    labelme, voc, yolo, supervisely = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    skip_txt = {"classes.txt", "readme.txt", "labels.txt", "train.txt", "val.txt", "test.txt"}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        suf = p.suffix.lower()
        if suf == ".json":
            try:
                d = json.loads(p.read_text())
            except Exception as e:
                unrecognised.append((rel, f"unreadable JSON: {e}"))
                continue
            if isinstance(d, dict) and {"images", "annotations", "categories"} <= d.keys():
                sets.append(read_coco(d, rel))
            elif p.name.lower() == "meta.json" and "classes" in d and "tags" in d:
                # Supervisely project metadata - consumed by read_supervisely via the package dir.
                continue
            elif isinstance(d, dict) and "objects" in d and "size" in d:
                # Supervisely: annotations live in <package>/File1/ann/*.json
                supervisely[p.parent.parent if p.parent.name == "ann" else p.parent].append(p)
            elif isinstance(d, dict) and "shapes" in d and "imagePath" in d:
                labelme[p.parent].append(p)
            else:
                keys = list(d.keys())[:8] if isinstance(d, dict) else type(d).__name__
                unrecognised.append((rel, f"JSON with unknown structure (top-level: {keys})"))
        elif suf == ".xml":
            try:
                tag = ET.parse(p).getroot().tag
            except Exception as e:
                unrecognised.append((rel, f"unreadable XML: {e}"))
                continue
            if tag == "annotation":
                voc[p.parent].append(p)
            elif tag == "annotations":
                sets.append(read_cvat(p, rel))
            else:
                unrecognised.append((rel, f"XML with unknown root tag <{tag}>"))
        elif suf == ".txt" and p.name.lower() not in skip_txt:
            if _looks_like_yolo(p):
                yolo[p.parent].append(p)
    for d, ps in supervisely.items():
        sets.append(read_supervisely(ps, str(d.relative_to(root)) or ".", d))
    for d, ps in labelme.items():
        sets.append(read_labelme(ps, str(d.relative_to(root)) or "."))
    for d, ps in voc.items():
        sets.append(read_voc(ps, str(d.relative_to(root)) or "."))
    for d, ps in yolo.items():
        sets.append(read_yolo(ps, str(d.relative_to(root)) or ".", root, img_index))
    return sets, unrecognised
