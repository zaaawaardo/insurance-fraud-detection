"""Shared utilities for the RF v2 improvement experiment.

Design constraints enforced here:
- The deployed 23-feature input contract is preserved.
- Deterministic sentinel recoding happens before splitting (no fitted state).
- Imputation, scaling and one-hot encoding live inside the sklearn Pipeline and
  are therefore fitted only on training folds.
- The holdout is reserved before tuning and is never used by these utilities for
  preprocessing, hyperparameter, or threshold decisions.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "rf_v2"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_DIR = MODELS_DIR / "baseline"
CANDIDATE_DIR = MODELS_DIR / "candidates" / "random_forest_v2"
DATA_PATH = PROJECT_ROOT / "DATA" / "row" / "insurance_claims" / "fraud_oracle.csv"
SPLIT_MANIFEST_PATH = EXPERIMENT_DIR / "split_manifest.json"

TARGET = "FraudFound_P"
DROP_COLUMNS = [
    TARGET,
    "PolicyNumber",
    "Fault",
    "RepNumber",
    "PoliceReportFiled",
    "WitnessPresent",
    "AgentType",
    "NumberOfSuppliments",
]

HOLDOUT_RANDOM_STATE = 2026
CV_RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
HOLDOUT_SIZE = 0.2

NUMERIC_COLUMNS = {
    "WeekOfMonth",
    "WeekOfMonthClaimed",
    "Age",
    "Deductible",
    "DriverRating",
    "Year",
}

BASELINE_RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "bootstrap": True,
    "criterion": "gini",
    "random_state": CV_RANDOM_STATE,
}

PREVIOUS_CANDIDATE_PARAMS = {
    "n_estimators": 300,
    "max_depth": 30,
    "min_samples_split": 5,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": CV_RANDOM_STATE,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2), encoding="utf-8")


def baseline_feature_names() -> list[str]:
    preprocessor = joblib.load(BASELINE_DIR / "preprocessor.pkl")
    return list(preprocessor.feature_names_in_)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load data and apply only deterministic, target-independent recoding."""
    df = pd.read_csv(DATA_PATH)
    y = df[TARGET].astype(int).reset_index(drop=True)
    X = df.drop(columns=DROP_COLUMNS).copy()

    # Sentinel values documented in the audit; no fitted parameters involved.
    X["Age"] = X["Age"].replace(0, np.nan)
    X["MonthClaimed"] = X["MonthClaimed"].replace("0", np.nan)
    X["DayOfWeekClaimed"] = X["DayOfWeekClaimed"].replace("0", np.nan)

    X = X.reset_index(drop=True)
    return df, X, y


def feature_variant(variant: str) -> tuple[list[str], list[str]]:
    """Return (input_features, used_features) for a feature variant.

    input_features is the DataFrame column contract seen by the Pipeline.
    used_features is the subset actually passed to the ColumnTransformer.
    """
    base = baseline_feature_names()
    if variant == "contract_23":
        return base, list(base)
    if variant == "no_vehicle_category":
        return base, [column for column in base if column != "VehicleCategory"]
    if variant == "with_age":
        with_age = list(base) + ["Age"]
        return with_age, with_age
    raise ValueError(f"Unknown feature variant: {variant}")


def make_preprocessor(
    input_features: list[str],
    used_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    numeric_columns = [column for column in used_features if column in NUMERIC_COLUMNS]
    categorical_columns = [column for column in used_features if column not in NUMERIC_COLUMNS]

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
    # Keep the declared input contract visible on the fitted object.
    preprocessor.input_feature_names_ = list(input_features)
    return preprocessor


def make_pipeline(
    estimator: Any,
    variant: str = "contract_23",
    scale_numeric: bool = True,
) -> Pipeline:
    input_features, used_features = feature_variant(variant)
    preprocessor = make_preprocessor(input_features, used_features, scale_numeric)
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def make_rf(params: dict[str, Any]) -> RandomForestClassifier:
    base = dict(BASELINE_RF_PARAMS)
    base.update(params)
    base.setdefault("n_jobs", 1)
    return RandomForestClassifier(**base)


def make_cv() -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=CV_RANDOM_STATE,
    )


def specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def binary_metrics(y_true: Iterable[int], probability: Iterable[float], threshold: float) -> dict[str, Any]:
    y_true = np.asarray(list(y_true), dtype=int)
    probability = np.asarray(list(probability), dtype=float)
    prediction = (probability >= threshold).astype(int)
    cm = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "specificity": specificity_score(y_true, prediction),
        "fpr": float(fp / (tn + fp)) if (tn + fp) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "brier": float(brier_score_loss(y_true, probability)),
        "predicted_fraud": int(prediction.sum()),
        "actual_fraud": int(y_true.sum()),
        "confusion_matrix": cm.tolist(),
    }


def threshold_search(y_true: Iterable[int], probability: Iterable[float]) -> tuple[float, list[dict[str, Any]]]:
    """Select threshold from OOF probabilities using a documented objective.

    Objective, in order:
      1. maximize F1 for the fraud class;
      2. break ties by higher precision;
      3. break ties by higher recall;
      4. break ties by threshold closest to 0.5.

    This uses development OOF probabilities only; no holdout labels are used.
    """
    y_true = np.asarray(list(y_true), dtype=int)
    probability = np.asarray(list(probability), dtype=float)
    rows: list[dict[str, Any]] = []
    for threshold in np.round(np.arange(0.01, 1.00, 0.01), 2):
        metrics = binary_metrics(y_true, probability, float(threshold))
        metrics.pop("confusion_matrix", None)
        rows.append(metrics)

    best = sorted(
        rows,
        key=lambda row: (
            -row["f1"],
            -row["precision"],
            -row["recall"],
            abs(row["threshold"] - 0.5),
        ),
    )[0]
    return float(best["threshold"]), rows


def evaluate_cv(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: RepeatedStratifiedKFold,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Fit each fold and return OOF probabilities plus per-fold metrics."""
    y_array = y.to_numpy(dtype=int)
    oof_sum = np.zeros(len(y_array), dtype=float)
    oof_count = np.zeros(len(y_array), dtype=int)
    fold_rows: list[dict[str, Any]] = []
    fold_probabilities: list[np.ndarray] = []
    fold_validation_indices: list[np.ndarray] = []

    for fold_number, (train_index, validation_index) in enumerate(cv.split(X, y_array), start=1):
        fitted = clone(estimator)
        fitted.fit(X.iloc[train_index], y_array[train_index])
        probability = fitted.predict_proba(X.iloc[validation_index])[:, 1]

        oof_sum[validation_index] += probability
        oof_count[validation_index] += 1
        fold_probabilities.append(probability)
        fold_validation_indices.append(np.asarray(validation_index))

        row = binary_metrics(y_array[validation_index], probability, threshold)
        row["fold"] = fold_number
        fold_rows.append(row)

    if np.any(oof_count == 0):
        raise RuntimeError("CV did not predict every development row at least once.")
    oof_probability = oof_sum / oof_count

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "mcc",
        "brier",
        "fpr",
        "fnr",
    ]
    mean_std = {
        name: {
            "mean": float(np.nanmean([row[name] for row in fold_rows])),
            "std": float(np.nanstd([row[name] for row in fold_rows], ddof=1)),
        }
        for name in metric_names
    }

    aggregate = binary_metrics(y_array, oof_probability, threshold)
    return {
        "threshold": float(threshold),
        "mean_std": mean_std,
        "fold_metrics": fold_rows,
        "aggregate": aggregate,
        "oof_probability": oof_probability,
        "fold_probabilities": fold_probabilities,
        "fold_validation_indices": fold_validation_indices,
    }


def metrics_from_folds(
    fold_probabilities: list[np.ndarray],
    fold_validation_indices: list[np.ndarray],
    y: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    y_array = y.to_numpy(dtype=int)
    rows = []
    for probability, validation_index in zip(fold_probabilities, fold_validation_indices):
        row = binary_metrics(y_array[validation_index], probability, threshold)
        rows.append(row)
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "fpr",
        "fnr",
        "mcc",
    ]
    return {
        name: {
            "mean": float(np.nanmean([row[name] for row in rows])),
            "std": float(np.nanstd([row[name] for row in rows], ddof=1)),
        }
        for name in metric_names
    }


def environment_info() -> dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "sklearn": importlib.metadata.version("scikit-learn"),
        "pandas": importlib.metadata.version("pandas"),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "joblib": importlib.metadata.version("joblib"),
    }
