"""Associate each damage detection with the vehicle part that contains it.

Both detectors output axis-aligned boxes, so association is overlap-based:
a damage box belongs to the part box that covers the largest fraction of the
damage area.  This is a transparent heuristic, not a learned model, and it is
reported with its overlap score so the UI can show uncertainty.
"""
from __future__ import annotations


def compute_iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-union of two ``[x1, y1, x2, y2]`` boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def containment(damage_box: list[float], part_box: list[float]) -> float:
    """Fraction of the damage box area covered by the part box."""
    ix1, iy1 = max(damage_box[0], part_box[0]), max(damage_box[1], part_box[1])
    ix2, iy2 = min(damage_box[2], part_box[2]), min(damage_box[3], part_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(0.0, damage_box[2] - damage_box[0]) * max(0.0, damage_box[3] - damage_box[1])
    return inter / area if area > 0 else 0.0


def associate_damage_to_part(damages: list[dict], parts: list[dict],
                             min_containment: float = 0.3) -> list[dict]:
    """Add ``part``, ``part_confidence`` and ``part_overlap`` to each damage dict."""
    out = []
    for d in damages:
        item = dict(d)
        item.setdefault("part", None)
        item.setdefault("part_confidence", None)
        item.setdefault("part_overlap", 0.0)
        if d.get("bbox") and parts:
            best, best_score = None, 0.0
            for p in parts:
                if not p.get("bbox"):
                    continue
                score = containment(d["bbox"], p["bbox"])
                if score > best_score:
                    best, best_score = p, score
            if best is not None and best_score >= min_containment:
                item["part"] = best.get("category")
                item["part_confidence"] = best.get("confidence")
                item["part_overlap"] = round(best_score, 4)
        out.append(item)
    return out
