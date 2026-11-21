"""Dataset inspector (ADDED FILE - not in the original structure).

WHY THIS FILE EXISTS
Phase 2 requires: count images/classes, find corrupted + duplicate images,
check class imbalance, check whether severity labels exist, and check whether
any image has BOTH part and damage annotations. This module does all of that
by reading what is actually on disk and writing a JSON + Markdown report.
It never invents numbers: anything it cannot measure is reported as such.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from src import config
from src.data.annotation_reader import classify_category, discover_annotation_sets, index_images


# ----------------------------------------------------------------------------- basics
def tree_summary(root: Path, max_depth: int = 3, max_items: int = 12) -> str:
    """Short text tree of the folder (so we can SEE the real layout, not assume it)."""
    root = Path(root)
    lines = [f"{root.name}/"]

    def walk(d: Path, depth: int, prefix: str):
        if depth > max_depth:
            return
        entries = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        dirs = [e for e in entries if e.is_dir()]
        files = [e for e in entries if e.is_file()]
        for e in dirs[:max_items]:
            n = sum(1 for _ in e.rglob("*") if _.is_file())
            lines.append(f"{prefix}{e.name}/  ({n} files inside)")
            walk(e, depth + 1, prefix + "    ")
        if len(dirs) > max_items:
            lines.append(f"{prefix}... {len(dirs) - max_items} more folders")
        for e in files[:max_items]:
            lines.append(f"{prefix}{e.name}")
        if len(files) > max_items:
            lines.append(f"{prefix}... {len(files) - max_items} more files")

    walk(root, 1, "    ")
    return "\n".join(lines)


def extension_inventory(root: Path) -> dict:
    return dict(Counter(p.suffix.lower() or "(none)" for p in Path(root).rglob("*") if p.is_file()).most_common())


def folder_role_warning(source: str, role: str) -> str | None:
    """The downloaded packages have misleading folder names - flag the contradiction."""
    s = str(source).lower()
    says_parts = "parts dataset" in s or "car_parts" in s
    says_damages = "damages dataset" in s or "car_damages" in s
    if says_parts and role == "damage":
        return ("Folder name suggests 'parts' but the class names are damage classes. "
                "Roles are decided from class names, not folder names - verify in the report.")
    if says_damages and role == "part":
        return ("Folder name suggests 'damages' but the class names are part classes. "
                "Roles are decided from class names, not folder names - verify in the report.")
    return None


# ----------------------------------------------------------------------------- image quality
def _dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8))
    px = list(g.tobytes())  # "L" mode: one byte per pixel
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def check_images(paths: list) -> dict:
    """Open every image: find corrupted files, size stats, exact duplicates (MD5), near-duplicates (dHash)."""
    corrupted, widths, heights = [], [], []
    md5s, dhashes = defaultdict(list), defaultdict(list)
    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:          # verify() invalidates the handle -> reopen
                widths.append(im.width)
                heights.append(im.height)
                dh = _dhash(im)
            md5s[hashlib.md5(Path(p).read_bytes()).hexdigest()].append(str(p))
            dhashes[dh].append(str(p))
        except Exception as e:
            corrupted.append({"path": str(p), "error": f"{type(e).__name__}: {e}"})
    dup = [v for v in md5s.values() if len(v) > 1]
    near = [v for v in dhashes.values() if len(v) > 1 and len({hashlib.md5(Path(x).read_bytes()).hexdigest() for x in v}) > 1]
    stats = {}
    if widths:
        stats = {"width_min": min(widths), "width_median": statistics.median(widths), "width_max": max(widths),
                 "height_min": min(heights), "height_median": statistics.median(heights), "height_max": max(heights)}
    return {"n_checked": len(paths), "n_corrupted": len(corrupted), "corrupted": corrupted[:50],
            "n_exact_duplicate_groups": len(dup), "exact_duplicates": dup[:50],
            "n_near_duplicate_groups": len(near), "near_duplicates_same_dhash": near[:50], "size_stats": stats}


# ----------------------------------------------------------------------------- per-set statistics
def set_statistics(s) -> dict:
    per_class = Counter(a.category for a in s.anns)
    img_per_class = defaultdict(set)
    for a in s.anns:
        img_per_class[a.category].add(a.image)
    per_image = Counter(a.image for a in s.anns)
    geom = Counter("polygon" if a.polygons else "bbox_only" if a.bbox else "none" for a in s.anns)
    rel_areas = []
    for a in s.anns:
        W, H = s.images.get(a.image, (None, None))
        if a.bbox and W and H:
            rel_areas.append(max(0, a.bbox[2] - a.bbox[0]) * max(0, a.bbox[3] - a.bbox[1]) / (W * H))
    counts = sorted(per_class.values())
    warning = folder_role_warning(s.source, s.role)
    return {
        "format": s.fmt, "source": s.source, "role": s.role,
        "n_images_listed": len(s.images), "n_images_with_annotations": len(per_image),
        "n_images_without_annotations": len(s.images) - len(per_image),
        "n_annotations": len(s.anns),
        "declared_categories": s.categories,
        "annotations_per_class": dict(per_class.most_common()),
        "images_per_class": {k: len(v) for k, v in sorted(img_per_class.items())},
        "unused_declared_categories": [c for c in s.categories if c not in per_class],
        "geometry_types": dict(geom),
        "annotations_per_image": {"min": min(per_image.values()), "median": statistics.median(per_image.values()),
                                  "max": max(per_image.values())} if per_image else {},
        "bbox_area_fraction_of_image": {"min": min(rel_areas), "median": statistics.median(rel_areas), "max": max(rel_areas)} if rel_areas else "Not measurable (image sizes unknown)",
        "imbalance_ratio_max_over_min": round(counts[-1] / counts[0], 1) if counts and counts[0] else None,
        "category_kind_hints": {c: classify_category(c) for c in s.categories},
        "extra_annotation_keys": sorted({k for a in s.anns for k in a.extra_keys}),
        "tags": sorted({t for a in s.anns for t in a.tags})[:50],
        "notes": s.notes + ([warning] if warning else []),
    }


def severity_scan(sets: list) -> dict:
    """Look for ANY sign of severity labels in class names or extra annotation fields."""
    hits = []
    for s in sets:
        for c in s.categories:
            if any(h in str(c).lower() for h in config.SEVERITY_NAME_HINTS):
                hits.append({"set": s.source, "where": "class name", "value": c})
        for k in {k for a in s.anns for k in a.extra_keys if k}:
            if any(h in str(k).lower() for h in config.SEVERITY_NAME_HINTS):
                hits.append({"set": s.source, "where": "annotation field", "value": k})
        for t in {t for a in s.anns for t in a.tags if t}:
            if any(h in str(t).lower() for h in config.SEVERITY_NAME_HINTS):
                hits.append({"set": s.source, "where": "annotation tag", "value": t})
    verdict = ("POSSIBLE severity information found - inspect manually before using it." if hits else
               "NO severity labels found in class names or annotation field names. This does not prove none exist "
               "elsewhere (e.g. a separate file) - treat severity as NOT available until verified.")
    return {"hits": hits, "verdict": verdict}


def pairing_scan(sets: list) -> dict:
    """How many images carry BOTH a part-type and a damage-type class? (uses name hints -> must be confirmed)."""
    kinds = defaultdict(set)
    for s in sets:
        for a in s.anns:
            k = classify_category(a.category)
            if k in ("part", "damage"):
                kinds[a.image].add(k)
    both = [i for i, k in kinds.items() if k == {"part", "damage"}]
    return {
        "images_with_part_class": sum("part" in k for k in kinds.values()),
        "images_with_damage_class": sum("damage" in k for k in kinds.values()),
        "images_with_both_part_and_damage": len(both),
        "example_paired_images": sorted(both)[:10],
        "caveat": "Based on class-name hints (src/config.py) and on file NAMES being identical across annotation sets. "
                  "Identical names could still be different pictures. Confirm by viewing images before relying on this.",
    }


# ----------------------------------------------------------------------------- main entry
def inspect_dataset(root: Path, name: str, out_dir: Path | None = None) -> dict:
    root = Path(root)
    out_dir = Path(out_dir or config.METRICS_DIR)
    has_content = root.exists() and any(f.is_file() and f.name != ".gitkeep" for f in root.rglob("*"))
    if not has_content:
        raise FileNotFoundError(
            f"'{root}' is missing or empty. Download and extract the dataset there first (see README.md, section 'Datasets').")
    img_index = index_images(root)
    all_paths = [p for ps in img_index.values() for p in ps]
    sets, unrecognised = discover_annotation_sets(root, img_index)

    disk_names = set(img_index)
    listed = {n for s in sets for n in s.images}
    report = {
        "dataset": name, "root": str(root),
        "folder_tree": tree_summary(root),
        "file_extensions": extension_inventory(root),
        "n_image_files_on_disk": len(all_paths),
        "n_duplicate_file_names_on_disk": sum(len(v) > 1 for v in img_index.values()),
        "image_quality": check_images(all_paths),
        "n_annotation_sets_found": len(sets),
        "dataset_roles": {s.source: s.role for s in sets},
        "annotation_sets": [set_statistics(s) for s in sets],
        "unrecognised_files": [{"path": p, "reason": r} for p, r in unrecognised[:50]],
        "listed_in_annotations_but_missing_on_disk": sorted(listed - disk_names)[:50],
        "n_listed_in_annotations_but_missing_on_disk": len(listed - disk_names),
        "n_on_disk_but_in_no_annotation_set": len(disk_names - listed),
        "severity_scan": severity_scan(sets),
        "pairing_scan": pairing_scan(sets),
    }
    report["documented_vs_measured"] = documented_vs_measured(name, report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_inspection.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / f"{name}_inspection.md").write_text(render_markdown(report))
    report["_sets"] = sets  # in-memory only (for plots/samples); not written to JSON above
    return report


def documented_vs_measured(name: str, rep: dict) -> list:
    """Compare what the dataset websites CLAIM with what we MEASURED. Mismatches are not errors, just facts to note."""
    claims = config.DOCUMENTED_CLAIMS.get(name)
    if not claims:
        return []
    n_ann = sum(s["n_annotations"] for s in rep["annotation_sets"])
    n_cls = len({c for s in rep["annotation_sets"] for c in s["annotations_per_class"]})
    out = [f"Measured: {rep['n_image_files_on_disk']} image files, {n_ann} annotations, {n_cls} classes in use."]
    for k, v in claims.items():
        if k != "source":
            out.append(f"Documented {k} = {v}")
    return out


def render_markdown(r: dict) -> str:
    L = [f"# Inspection report: {r['dataset']}", f"Root: `{r['root']}`", "", "## Folder tree", "```", r["folder_tree"], "```", "",
         f"## Files\n- Image files on disk: **{r['n_image_files_on_disk']}**\n- Extensions: {r['file_extensions']}",
         f"- File names that repeat in different folders: {r['n_duplicate_file_names_on_disk']}", "", "## Image quality"]
    q = r["image_quality"]
    L += [f"- Corrupted: **{q['n_corrupted']}**", f"- Exact duplicate groups (same bytes): **{q['n_exact_duplicate_groups']}**",
          f"- Near-duplicate groups (same visual hash, different bytes): **{q['n_near_duplicate_groups']}**", f"- Size stats: {q['size_stats']}", "",
          f"## Annotation sets found: {r['n_annotation_sets_found']}"]
    for s in r["annotation_sets"]:
        L += [f"\n### `{s['source']}` ({s['format']}, role: **{s.get('role', 'unknown')}**)",
              f"- Images listed: {s['n_images_listed']} (with annotations: {s['n_images_with_annotations']}, without: {s['n_images_without_annotations']})",
              f"- Annotations: **{s['n_annotations']}**; geometry: {s['geometry_types']}",
              f"- Annotations per image: {s['annotations_per_image']}", f"- BBox area / image area: {s['bbox_area_fraction_of_image']}",
              f"- Imbalance (largest class / smallest class): {s['imbalance_ratio_max_over_min']}",
              f"- Declared classes unused: {s['unused_declared_categories']}", f"- Extra annotation fields: {s['extra_annotation_keys']}"]
        if s["notes"]:
            L.append(f"- Notes: {s['notes']}")
        L += ["", "| Class | Annotations | Images | Name-hint kind (verify!) |", "|---|---:|---:|---|"]
        for c, n in s["annotations_per_class"].items():
            L.append(f"| {c} | {n} | {s['images_per_class'].get(c)} | {s['category_kind_hints'].get(c)} |")
    L += ["", "## Problems", f"- Listed in annotations but missing on disk: {r['n_listed_in_annotations_but_missing_on_disk']}",
          f"- On disk but in no annotation set: {r['n_on_disk_but_in_no_annotation_set']}", f"- Unrecognised files: {r['unrecognised_files']}",
          "", "## Severity labels", r["severity_scan"]["verdict"], str(r["severity_scan"]["hits"]),
          "", "## Part/damage pairing", json.dumps(r["pairing_scan"], indent=2), "", "## Documented vs measured"]
    L += [f"- {x}" for x in r["documented_vs_measured"]]
    return "\n".join(L) + "\n"
