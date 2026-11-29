"""Read-only loaders for the two existing prediction CSV files.

Rows are returned exactly as stored. Any summary numbers are explicitly
labelled as derived from the original file; nothing is recomputed into a new
prediction or written back to disk.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd

from .config import CNN_CSV, CNN_COLUMNS, DAMAGE_TYPES, NLP_CSV, NLP_COLUMNS, PROJECT_ROOT
from .validation import ValidationReport, validate_cnn, validate_nlp


class DatasetUnavailable(RuntimeError):
    """Raised when a locally provisioned source CSV is not present."""


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain JSON types without changing values."""

    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def records_from(df: pd.DataFrame, columns: tuple[str, ...]) -> list[dict]:
    """Copy the selected original columns into JSON-safe dictionaries."""

    subset = df.loc[:, list(columns)]
    # to_dict("records") keeps each column's native type, unlike iterrows(),
    # which would cast every numeric value in a row to a single dtype.
    return [
        {column: _jsonable(row[column]) for column in columns}
        for row in subset.to_dict("records")
    ]


@dataclass(frozen=True)
class DatasetSnapshot:
    name: str
    path: str
    columns: tuple[str, ...]
    validation: ValidationReport
    rows: list[dict]
    summary: dict

    def as_dict(self) -> dict:
        return {
            "module": self.name,
            "source_file": self.path,
            "columns": list(self.columns),
            "validation": self.validation.as_dict(),
            "row_count": len(self.rows),
            "rows": self.rows,
            "summary": self.summary,
        }


def _nlp_summary(df: pd.DataFrame) -> dict:
    labels = df["FraudLabel"].value_counts().to_dict()
    splits = df["split"].value_counts().to_dict()
    scores = df["p_text_fraud"]
    predicted = (scores >= 0.5).astype(int)
    actual = df["FraudLabel"].astype(int)

    tp = int(((predicted == 1) & (actual == 1)).sum())
    fp = int(((predicted == 1) & (actual == 0)).sum())
    fn = int(((predicted == 0) & (actual == 1)).sum())
    tn = int(((predicted == 0) & (actual == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )

    top = df.sort_values("p_text_fraud", ascending=False).head(10)
    top_rows = [
        {
            "ClaimID": _jsonable(row["ClaimID"]),
            "p_text_fraud": _jsonable(row["p_text_fraud"]),
            "FraudLabel": _jsonable(row["FraudLabel"]),
            "split": _jsonable(row["split"]),
        }
        for row in top[["ClaimID", "p_text_fraud", "FraudLabel", "split"]].to_dict("records")
    ]

    return {
        "derived_from_csv": True,
        "row_count": len(df),
        "label_counts": {str(k): int(v) for k, v in labels.items()},
        "split_counts": {str(k): int(v) for k, v in splits.items()},
        "score_min": _jsonable(scores.min()),
        "score_max": _jsonable(scores.max()),
        "score_mean": round(float(scores.mean()), 6),
        "score_median": _jsonable(scores.median()),
        "threshold_note": (
            "No NLP decision threshold was supplied. The 0.5 cutoff below is "
            "only for a derived confusion matrix; the original p_text_fraud "
            "scores are preserved unchanged."
        ),
        "derived_at_0_5": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": round(precision, 6) if precision is not None else None,
            "recall": round(recall, 6) if recall is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        },
        "top_scores_preserved": top_rows,
    }


def _cnn_summary(df: pd.DataFrame) -> dict:
    exact = int(df["exact_match"].sum())
    per_damage = {}
    for damage in DAMAGE_TYPES:
        truth = df[f"{damage}_true"].astype(int)
        scores = df[f"{damage}_score"]
        predicted = (scores >= 0.5).astype(int)
        tp = int(((predicted == 1) & (truth == 1)).sum())
        fp = int(((predicted == 1) & (truth == 0)).sum())
        fn = int(((predicted == 0) & (truth == 1)).sum())
        tn = int(((predicted == 0) & (truth == 0)).sum())
        per_damage[damage] = {
            "true_count": int(truth.sum()),
            "predicted_count_at_0_5": int(predicted.sum()),
            "mean_score": round(float(scores.mean()), 6),
            "exact_agreement_at_0_5": tp + tn,
            "false_positive_at_0_5": fp,
            "false_negative_at_0_5": fn,
        }

    return {
        "derived_from_csv": True,
        "row_count": len(df),
        "exact_match_count": exact,
        "exact_match_rate": round(exact / len(df), 6) if len(df) else None,
        "true_damage_types_distribution": {
            str(k): int(v)
            for k, v in df["true_damage_types"].value_counts().head(12).items()
        },
        "predicted_damage_types_distribution": {
            str(k): int(v)
            for k, v in df["predicted_damage_types"].value_counts().head(12).items()
        },
        "per_damage_type": per_damage,
        "label_space_note": (
            "CNN targets are damage types, not fraud labels. These scores must "
            "not be interpreted as a fraud probability."
        ),
        "threshold_note": (
            "The 0.5 cutoff in per_damage_type is only for a derived agreement "
            "count; original *_score values are preserved unchanged."
        ),
    }


@lru_cache(maxsize=1)
def load_nlp() -> DatasetSnapshot:
    if not NLP_CSV.is_file():
        raise DatasetUnavailable(
            f"Source CSV not found: {NLP_CSV.relative_to(PROJECT_ROOT)}"
        )
    df = pd.read_csv(NLP_CSV)
    report = validate_nlp(df, source=NLP_CSV.name)
    return DatasetSnapshot(
        name="nlp",
        path=str(NLP_CSV.relative_to(PROJECT_ROOT)),
        columns=tuple(df.columns),
        validation=report,
        rows=records_from(df, NLP_COLUMNS),
        summary=_nlp_summary(df),
    )


@lru_cache(maxsize=1)
def load_cnn() -> DatasetSnapshot:
    if not CNN_CSV.is_file():
        raise DatasetUnavailable(
            f"Source CSV not found: {CNN_CSV.relative_to(PROJECT_ROOT)}"
        )
    df = pd.read_csv(CNN_CSV)
    report = validate_cnn(df, source=CNN_CSV.name)
    return DatasetSnapshot(
        name="cnn",
        path=str(CNN_CSV.relative_to(PROJECT_ROOT)),
        columns=tuple(df.columns),
        validation=report,
        rows=records_from(df, CNN_COLUMNS),
        summary=_cnn_summary(df),
    )
