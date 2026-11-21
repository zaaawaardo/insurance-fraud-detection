"""Build the final JSON result.

Contract (from PROJECT_HANDOFF.md):
    {"image": "car.jpg",
     "detections": [{"part": ...,
                     "damage_type": ...,
                     "severity": ...,
                     "confidence": ...,
                     "bbox": [x1, y1, x2, y2]}]}

Unknown values are returned as ``null`` (part/bbox) or ``"unknown"`` (severity),
never guessed.
"""
from __future__ import annotations

from pathlib import Path

from src.severity.severity_labels import UNKNOWN, validate_severity


def normalize_bbox(bbox) -> list[float] | None:
    if not bbox:
        return None
    if len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [round(float(v), 2) for v in bbox]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def format_detection(det: dict) -> dict:
    """Normalise one raw detector output into the public schema."""
    damage = det.get("damage_type") or det.get("category")
    part = det.get("part")
    severity = det.get("severity", UNKNOWN)
    try:
        severity = validate_severity(severity)
    except ValueError:
        severity = UNKNOWN
    confidence = det.get("confidence")
    try:
        confidence = round(float(confidence), 4) if confidence is not None else None
    except (TypeError, ValueError):
        confidence = None
    out = {
        "part": str(part) if part else None,
        "damage_type": str(damage) if damage else "unknown",
        "severity": severity,
        "confidence": confidence,
        "bbox": normalize_bbox(det.get("bbox")),
    }
    if det.get("part_confidence") is not None:
        out["part_confidence"] = round(float(det["part_confidence"]), 4)
    if det.get("part_overlap") is not None:
        out["part_overlap"] = round(float(det["part_overlap"]), 4)
    return out


def build_result(image: str | Path, detections: list[dict], source: str = "yolo11n",
                 notes: list[str] | None = None) -> dict:
    """Assemble the final result dictionary. ``image`` keeps only the file name."""
    formatted = [format_detection(d) for d in detections]
    formatted.sort(key=lambda d: (d["confidence"] is None, -(d["confidence"] or 0.0)))
    return {
        "image": Path(image).name,
        "source": source,
        "n_detections": len(formatted),
        "detections": formatted,
        "notes": list(notes or []),
    }
