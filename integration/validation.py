"""Strict, read-only schema validation for the supplied prediction CSVs.

Validators never alter a DataFrame. They report problems with row numbers so
that a bad file is shown explicitly in the UI instead of being guessed around.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterable

import pandas as pd

from .config import CNN_COLUMNS, DAMAGE_TYPES, NLP_COLUMNS


@dataclass
class ValidationReport:
    """Outcome of validating one source file."""

    source: str
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    row_count: int = 0
    column_count: int = 0

    def add_error(self, message: str) -> None:
        self.ok = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "row_count": self.row_count,
            "column_count": self.column_count,
        }


def _check_schema(df: pd.DataFrame, expected: Iterable[str], report: ValidationReport) -> None:
    expected = tuple(expected)
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        report.add_error(f"Missing required columns: {missing}")
    if extra:
        report.add_error(f"Unexpected columns: {extra}")
    report.column_count = len(df.columns)
    report.row_count = len(df)


def _check_nulls(df: pd.DataFrame, report: ValidationReport) -> None:
    nulls = df.isna().sum()
    for column, count in nulls.items():
        if count:
            report.add_error(f"Column '{column}' has {int(count)} null value(s)")


def _check_values(
    df: pd.DataFrame,
    column: str,
    predicate: Callable[[pd.Series], pd.Series],
    description: str,
    report: ValidationReport,
) -> None:
    if column not in df.columns:
        return
    bad = ~predicate(df[column])
    count = int(bad.sum())
    if count:
        examples = df.loc[bad, column].head(5).tolist()
        report.add_error(
            f"Column '{column}' violates {description}: {count} row(s), examples {examples}"
        )


def _is_binary(series: pd.Series) -> pd.Series:
    return series.isin([0, 1])


def _is_0_1_float(series: pd.Series) -> pd.Series:
    return series.between(0.0, 1.0) & series.notna()


def _is_nonempty_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().ne("")


def validate_nlp(df: pd.DataFrame, source: str = "text_oof_scores.csv") -> ValidationReport:
    """Validate the NLP CSV without modifying it."""

    report = ValidationReport(source=source)
    _check_schema(df, NLP_COLUMNS, report)
    _check_nulls(df, report)

    if "row_id" in df.columns:
        if not pd.api.types.is_integer_dtype(df["row_id"]):
            report.add_error("Column 'row_id' must be integer typed")
        _check_values(df, "row_id", lambda s: s >= 0, "non-negative row_id", report)
        if df["row_id"].duplicated().any():
            report.add_error("Column 'row_id' contains duplicate values")

    if "ClaimID" in df.columns:
        _check_values(df, "ClaimID", _is_nonempty_text, "non-empty ClaimID", report)
        _check_values(
            df,
            "ClaimID",
            lambda s: s.astype(str).str.match(r"^CLM-\d+$"),
            "ClaimID format CLM-<digits>",
            report,
        )
        if df["ClaimID"].duplicated().any():
            report.add_error("Column 'ClaimID' contains duplicate values")

    _check_values(df, "Description", _is_nonempty_text, "non-empty Description", report)
    _check_values(df, "FraudLabel", _is_binary, "FraudLabel in {0, 1}", report)
    _check_values(df, "split", lambda s: s.isin(["train", "test"]), "split in {train, test}", report)
    _check_values(df, "p_text_fraud", _is_0_1_float, "p_text_fraud in [0, 1]", report)

    if "p_text_fraud" in df.columns and report.ok:
        above = int((df["p_text_fraud"] >= 0.5).sum())
        report.add_warning(
            f"{above}/{len(df)} rows have p_text_fraud >= 0.5. "
            "No NLP decision threshold was supplied; the CSV score is preserved as-is."
        )
    return report


def validate_cnn(df: pd.DataFrame, source: str = "cnn_test_predictions.csv") -> ValidationReport:
    """Validate the CNN CSV without modifying it."""

    report = ValidationReport(source=source)
    _check_schema(df, CNN_COLUMNS, report)
    _check_nulls(df, report)

    if "image_id" in df.columns:
        _check_values(df, "image_id", _is_nonempty_text, "non-empty image_id", report)
        if df["image_id"].duplicated().any():
            report.add_error("Column 'image_id' contains duplicate values")

    _check_values(df, "true_damage_types", _is_nonempty_text, "non-empty true_damage_types", report)
    _check_values(
        df, "predicted_damage_types", _is_nonempty_text, "non-empty predicted_damage_types", report
    )
    _check_values(df, "exact_match", _is_binary, "exact_match in {0, 1}", report)

    for damage in DAMAGE_TYPES:
        _check_values(df, f"{damage}_true", _is_binary, f"{damage}_true in {{0, 1}}", report)
        _check_values(df, f"{damage}_score", _is_0_1_float, f"{damage}_score in [0, 1]", report)

    return report
