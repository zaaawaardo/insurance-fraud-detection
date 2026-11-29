"""Adapter around the already-trained Random Forest.

``predict.py`` was updated to load the frozen RF v2 pipeline and threshold;
this module imports it read-only, supplies form metadata and coerces form input
to the dtypes the pipeline expects.
"""

import sys
from functools import lru_cache
from typing import Any

import pandas as pd

from .config import MAX_OPTIONS_PER_FIELD, PROJECT_ROOT, RF_DEFAULT_VALUES, RF_NUMERIC_FEATURES, TABULAR_CSV
from .datasets import _jsonable


@lru_cache(maxsize=1)
def _predict_module():
    """Import the existing predict.py lazily (read-only)."""

    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib

    return importlib.import_module("predict")


@lru_cache(maxsize=1)
def expected_columns() -> tuple[str, ...]:
    return tuple(_predict_module().preprocessor.feature_names_in_)


@lru_cache(maxsize=1)
def _tabular_options() -> dict[str, list[Any]]:
    """Read-only distinct values used to populate categorical form selects."""

    columns = [c for c in expected_columns() if c not in RF_NUMERIC_FEATURES]
    df = pd.read_csv(TABULAR_CSV, usecols=columns)
    options: dict[str, list[Any]] = {}
    for column in columns:
        values = df[column].dropna().astype(str).unique().tolist()
        values = sorted(values)[:MAX_OPTIONS_PER_FIELD]
        options[column] = values
    return options


def rf_metadata() -> dict:
    module = _predict_module()
    columns = expected_columns()
    return {
        "module": "random_forest",
        "status": "AVAILABLE",
        "winner": "rf_tuned_contract_23",
        "feature_contract": "contract_23",
        "source_files": [
            "predict.py",
            "models/candidates/random_forest_v2/pipeline.pkl",
            "models/candidates/random_forest_v2/threshold.pkl",
        ],
        "threshold": _jsonable(module.threshold),
        "expected_feature_count": len(columns),
        "expected_columns": list(columns),
        "model_parameters": {
            key: _jsonable(value)
            for key, value in module.model.named_steps["model"].get_params().items()
        },
        "note": (
            "Live prediction uses the frozen rf_tuned_contract_23 pipeline "
            "through predict_fraud(); no retraining occurs. The threshold is "
            "loaded from the frozen RF v2 artifact."
        ),
    }


def rf_fields() -> dict:
    """Return form field definitions derived from the saved preprocessor."""

    fields = []
    options = _tabular_options()
    for column in expected_columns():
        numeric = column in RF_NUMERIC_FEATURES
        fields.append(
            {
                "name": column,
                "type": "number" if numeric else "select" if options.get(column) else "text",
                "default": _jsonable(RF_DEFAULT_VALUES.get(column, "" if not numeric else 0)),
                "options": options.get(column, []) if not numeric else [],
                "required": True,
            }
        )
    return {"fields": fields, "count": len(fields)}


def predict_from_form(payload: dict) -> dict:
    """Call predict_fraud() with validated, typed values for the frozen winner."""

    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    columns = expected_columns()
    data: dict[str, Any] = {}
    for column in columns:
        if column not in payload:
            raise ValueError(f"Missing feature: {column}")
        raw = payload[column]
        if column in RF_NUMERIC_FEATURES:
            if raw is None or str(raw).strip() == "":
                raise ValueError(f"Feature '{column}' must be numeric")
            try:
                data[column] = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{column}' must be numeric") from exc
        else:
            if raw is None or str(raw).strip() == "":
                raise ValueError(f"Feature '{column}' must not be empty")
            data[column] = str(raw).strip()

    result = _predict_module().predict_fraud(data)
    return {
        "module": "random_forest",
        "prediction": result["prediction"],
        "fraud_probability": result["fraud_probability"],
        "threshold": _jsonable(result["threshold"]),
        "source": (
            "predict.py -> predict_fraud() "
            "(frozen rf_tuned_contract_23 pipeline)"
        ),
        "independence": "Independent Random Forest result; not combined with NLP or CNN.",
    }
