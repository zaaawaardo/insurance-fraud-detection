"""Facade used by the HTTP layer.

All module results are kept in separate top-level keys. This module contains
no join, merge, crosswalk, weighting, or aggregation logic.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import preservation, rf_adapter
from .config import (
    CNN_COLUMNS,
    CNN_CSV,
    DEFAULT_PAGE_SIZE,
    DOCUMENTED_RF_METRICS,
    INDEPENDENCE_NOTICE,
    MAX_PAGE_SIZE,
    NLP_COLUMNS,
    NLP_CSV,
    PROJECT_ROOT,
    TABULAR_CSV,
)
from .datasets import DatasetUnavailable, load_cnn, load_nlp


def _page(limit: Optional[int], offset: Optional[int]) -> tuple[int, int]:
    try:
        size = int(limit) if limit is not None else DEFAULT_PAGE_SIZE
        start = int(offset) if offset is not None else 0
    except (TypeError, ValueError) as exc:
        raise ValueError("limit and offset must be integers") from exc
    size = max(1, min(size, MAX_PAGE_SIZE))
    start = max(0, start)
    return size, start


def _source_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def _unavailable_section(
    module: str, columns: tuple[str, ...], path: Path, exc: DatasetUnavailable
) -> dict:
    """Report an absent local CSV without inventing rows, scores or metrics."""

    return {
        "module": module,
        "status": "DATA NOT AVAILABLE",
        "data_available": False,
        "source_file": _source_path(path),
        "columns": list(columns),
        "row_count": None,
        "rows": [],
        "summary": None,
        "validation": None,
        "error": str(exc),
    }


def _unavailable_rows(
    module: str,
    columns: tuple[str, ...],
    size: int,
    start: int,
    exc: DatasetUnavailable,
) -> dict:
    return {
        "module": module,
        "status": "DATA NOT AVAILABLE",
        "data_available": False,
        "columns": list(columns),
        "total_matching": None,
        "limit": size,
        "offset": start,
        "rows": [],
        "error": str(exc),
        "note": "No replacement data is generated.",
    }


def build_summary() -> dict:
    """Build the dashboard payload with three independent module sections."""

    try:
        nlp = load_nlp()
        nlp_error = None
    except DatasetUnavailable as exc:
        nlp = None
        nlp_error = exc

    try:
        cnn = load_cnn()
        cnn_error = None
    except DatasetUnavailable as exc:
        cnn = None
        cnn_error = exc

    try:
        rf = rf_adapter.rf_metadata()
    except Exception as exc:  # pragma: no cover - depends on local artifacts
        rf = {
            "module": "random_forest",
            "status": "ERROR",
            "error": str(exc),
            "source_files": [
                "predict.py",
                "models/candidates/random_forest_v2/pipeline.pkl",
                "models/candidates/random_forest_v2/threshold.pkl",
            ],
        }

    if nlp is None:
        nlp_section = _unavailable_section("nlp", NLP_COLUMNS, NLP_CSV, nlp_error)
    else:
        nlp_section = {
            "module": "nlp",
            "status": "AVAILABLE" if nlp.validation.ok else "VALIDATION_ERROR",
            "source_file": nlp.path,
            "columns": list(NLP_COLUMNS),
            "row_count": len(nlp.rows),
            "validation": nlp.validation.as_dict(),
            "summary": nlp.summary,
            "result_note": "Text fraud scores copied from the original CSV; no live NLP model is run.",
        }

    if cnn is None:
        cnn_section = _unavailable_section("cnn", CNN_COLUMNS, CNN_CSV, cnn_error)
    else:
        cnn_section = {
            "module": "cnn",
            "status": "AVAILABLE" if cnn.validation.ok else "VALIDATION_ERROR",
            "source_file": cnn.path,
            "columns": list(CNN_COLUMNS),
            "row_count": len(cnn.rows),
            "validation": cnn.validation.as_dict(),
            "summary": cnn.summary,
            "result_note": "Damage predictions copied from the original CSV; not a fraud verdict.",
        }

    rf_section = dict(rf)
    rf_section["documented_metrics"] = DOCUMENTED_RF_METRICS

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notice": INDEPENDENCE_NOTICE,
        "independence": {
            "verified_mapping": False,
            "record_level_join_performed": False,
            "combined_score_present": False,
            "rule": "Results are displayed side by side only; never merged or averaged.",
        },
        "modules": {
            "random_forest": rf_section,
            "nlp": nlp_section,
            "cnn": cnn_section,
        },
        "preservation": preservation.check(),
    }


def nlp_rows(
    search: str = "",
    split: Optional[str] = None,
    label: Optional[str] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
) -> dict:
    """Return original NLP rows with light filtering; values are not modified."""

    size, start = _page(limit, offset)
    try:
        rows = load_nlp().rows
    except DatasetUnavailable as exc:
        return _unavailable_rows("nlp", NLP_COLUMNS, size, start, exc)
    needle = (search or "").strip().lower()

    filtered = []
    for row in rows:
        if split and row["split"] != split:
            continue
        if label is not None and str(row["FraudLabel"]) != str(label):
            continue
        if needle:
            haystack = f"{row['ClaimID']} {row['Description']}".lower()
            if needle not in haystack:
                continue
        filtered.append(row)

    return {
        "module": "nlp",
        "columns": list(NLP_COLUMNS),
        "total_matching": len(filtered),
        "limit": size,
        "offset": start,
        "rows": filtered[start : start + size],
        "note": "Rows and scores are copied verbatim from text_oof_scores.csv.",
    }


def cnn_rows(
    search: str = "",
    damage: Optional[str] = None,
    exact: Optional[str] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
) -> dict:
    """Return original CNN rows with light filtering; values are not modified."""

    size, start = _page(limit, offset)
    try:
        rows = load_cnn().rows
    except DatasetUnavailable as exc:
        return _unavailable_rows("cnn", CNN_COLUMNS, size, start, exc)
    needle = (search or "").strip().lower()

    filtered = []
    for row in rows:
        if exact is not None and str(row["exact_match"]) != str(exact):
            continue
        if damage:
            types = {
                token.strip()
                for field in ("true_damage_types", "predicted_damage_types")
                for token in str(row[field]).split(";")
            }
            if damage not in types:
                continue
        if needle:
            haystack = (
                f"{row['image_id']} {row['true_damage_types']} {row['predicted_damage_types']}"
            ).lower()
            if needle not in haystack:
                continue
        filtered.append(row)

    return {
        "module": "cnn",
        "columns": list(CNN_COLUMNS),
        "total_matching": len(filtered),
        "limit": size,
        "offset": start,
        "rows": filtered[start : start + size],
        "note": "Rows and damage scores are copied verbatim from cnn_test_predictions.csv.",
    }


def rf_predict(payload: dict) -> dict:
    return rf_adapter.predict_from_form(payload)


def rf_fields() -> dict:
    try:
        return rf_adapter.rf_fields()
    except FileNotFoundError:
        source = _source_path(TABULAR_CSV)
        return {
            "status": "LOCAL OPTIONS NOT AVAILABLE",
            "data_available": False,
            "fields": [],
            "count": 0,
            "source_file": source,
            "error": f"Source CSV not found: {source}",
            "note": (
                "Form options are derived from the local tabular CSV; "
                "no replacement options are generated."
            ),
        }
