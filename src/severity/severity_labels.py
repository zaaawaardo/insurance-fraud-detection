"""Severity label definitions and loading rules.

IMPORTANT: neither dataset contains severity labels (verified during the
2026-11-13 inspection: no severity class names, fields or tags).  The
definitions below are a **proposed human labelling protocol**, not dataset
labels, and must never be presented as measured ground truth.
"""
from __future__ import annotations

import csv
from pathlib import Path

SEVERITY_LEVELS = ("minor", "moderate", "severe")
UNKNOWN = "unknown"

# Proposed protocol (from PROJECT_HANDOFF.md section 7). A human must label a
# reviewed subset; the model must not infer mechanical safety or hidden damage.
LABELLING_PROTOCOL = {
    "minor": "small scratch, paint chip, or shallow dent; cosmetic only",
    "moderate": "noticeable dent, significant crack, or larger deformation",
    "severe": "major deformation, missing component, or extensive damage",
    "rule": "Label only what is visible in the photo. If it cannot be judged, use 'unknown'.",
}


class SeverityUnavailableError(RuntimeError):
    """Raised when severity is requested but no verified labels/model exist."""


def validate_severity(value: str) -> str:
    v = str(value).strip().lower()
    if v in SEVERITY_LEVELS:
        return v
    if v in ("", "unknown", "n/a", "na", "null", "none"):
        return UNKNOWN
    raise ValueError(f"Invalid severity '{value}'. Valid: {SEVERITY_LEVELS} + '{UNKNOWN}'")


def load_severity_labels(path: Path) -> dict[str, str]:
    """Load a human-labelled CSV with columns ``image,severity``.

    The file does not exist yet.  When someone creates it, this function
    validates every value and raises on malformed rows instead of guessing.
    """
    path = Path(path)
    if not path.exists():
        raise SeverityUnavailableError(
            f"No severity label file at '{path}'. Severity is unavailable until a human "
            f"labels a reviewed subset using LABELLING_PROTOCOL in src/severity/severity_labels.py.")
    labels: dict[str, str] = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"image", "severity"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"CSV must contain columns {sorted(required)}; got {reader.fieldnames}")
        for row in reader:
            labels[Path(row["image"]).name] = validate_severity(row["severity"])
    return labels
