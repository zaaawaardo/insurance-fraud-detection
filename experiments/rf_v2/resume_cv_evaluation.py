"""CV-only resume of experiments/rf_v2/search_models.py (PREPARED, NOT EXECUTED).

Guarantees enforced by this script:
  * It never runs RandomizedSearchCV. All four searches are read verbatim from
    experiments/rf_v2/search_summary.json (best_params only).
  * It never calls common.load_raw(). The source CSV is read with a row filter
    that admits ONLY development rows; holdout rows are never parsed into a
    DataFrame. Holdout indices, features, labels and statistics are never read.
  * It structurally verifies that all eight candidate pipelines are identical
    to search_models.py lines 204-237 before any fitting occurs.
  * It never imports or calls finalize_and_report.py.
  * It does not modify search_models.py, finalize_and_report.py,
    search_summary.json, split_manifest.json, or any other pre-existing file.
  * Every candidate is checkpointed with atomic writes before the next begins.
  * Canonical artifacts are staged with a ready marker and published with
    atomic renames, so an interruption between NPZ and JSON publication is
    resumable without overwriting or discarding work.

Expected runtime: ~20 minutes (18-25 min). Saved work: ~3 h 26 min of searches.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (
    BASELINE_DIR,
    BASELINE_RF_PARAMS,
    DATA_PATH,
    DROP_COLUMNS,
    EXPERIMENT_DIR,
    NUMERIC_COLUMNS,
    PREVIOUS_CANDIDATE_PARAMS,
    SPLIT_MANIFEST_PATH,
    TARGET,
    baseline_feature_names,
    environment_info,
    evaluate_cv,
    feature_variant,
    jsonable,
    make_cv,
    make_pipeline,
    make_rf,
    sha256,
)

SUMMARY_PATH = EXPERIMENT_DIR / "search_summary.json"
CHECKPOINT_DIR = EXPERIMENT_DIR / "resume_checkpoints"
STAGING_DIR = CHECKPOINT_DIR / "canonical_staging"
COMPARISON_PATH = EXPERIMENT_DIR / "cv_comparison.json"
NPZ_PATH = EXPERIMENT_DIR / "cv_fold_predictions.npz"
PROGRESS_PATH = CHECKPOINT_DIR / "progress.json"
CANONICAL_MANIFEST_PATH = CHECKPOINT_DIR / "canonical_manifest.json"
STAGED_NPZ = STAGING_DIR / NPZ_PATH.name
STAGED_JSON = STAGING_DIR / COMPARISON_PATH.name
STAGED_READY = STAGING_DIR / "ready.json"

SCHEMA = "rf_v2_cv_resume_v1"
CV_SPEC = "RepeatedStratifiedKFold(5 folds x 3 repeats, random_state=42)"
THRESHOLD = 0.5
N_FOLDS = 15  # 5 folds x 3 repeats
EXPECTED_DEV_ROWS = 12336
LOG_TOLERANCE = 5e-4  # logged values are rounded to 4 decimals; 10x rounding slack

SEARCH_NAMES = (
    "random_forest_contract_23",
    "extra_trees_contract_23",
    "hist_gradient_boosting_contract_23",
    "logistic_regression_contract_23",
)

CANDIDATE_ORDER = (
    "rf_baseline_config",
    "rf_previous_candidate",
    "rf_tuned_contract_23",
    "rf_tuned_no_vehicle_category",
    "rf_tuned_with_age_experimental",
    "extra_trees_tuned",
    "hist_gradient_boosting_tuned",
    "logistic_regression_tuned",
)

# Four-decimal values printed in the captured worker stdout at 21:15:04.
LOGGED_METRICS: dict[str, dict[str, float]] = {
    "rf_baseline_config": {
        "pr_auc_mean": 0.1596,
        "pr_auc_std": 0.0219,
        "roc_auc_mean": 0.7286,
        "f1_mean": 0.1810,
    },
    "rf_previous_candidate": {
        "pr_auc_mean": 0.1716,
        "pr_auc_std": 0.0222,
        "roc_auc_mean": 0.7384,
        "f1_mean": 0.2122,
    },
    "rf_tuned_contract_23": {
        "pr_auc_mean": 0.1777,
        "pr_auc_std": 0.0237,
        "roc_auc_mean": 0.7473,
        "f1_mean": 0.2157,
    },
    "rf_tuned_no_vehicle_category": {
        "pr_auc_mean": 0.1710,
        "pr_auc_std": 0.0202,
        "roc_auc_mean": 0.7461,
        "f1_mean": 0.2175,
    },
}


# ---------------------------------------------------------------------------
# Atomic I/O helpers (all writes go through temp file + fsync + os.replace)
# ---------------------------------------------------------------------------
def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    data = json.dumps(jsonable(payload), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write(path, data)


def _write_npz_atomic(path: Path, payload: dict[str, np.ndarray]) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    _atomic_write(path, buffer.getvalue())


def _fingerprint(payload: Any) -> str:
    encoded = json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Holdout-isolated manifest / data loading
# ---------------------------------------------------------------------------
def _manifest_field(text: str, key: str) -> Any:
    """Decode ONE named JSON value without decoding the rest of the document.

    Only the three whitelisted fields used below are ever requested. In
    particular, "holdout_indices" is never requested or materialized.
    """
    needle = f'"{key}"'
    start = text.find(needle)
    if start < 0:
        raise RuntimeError(f"Manifest field not found: {key}")
    cursor = start + len(needle)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != ":":
        raise RuntimeError(f"Malformed manifest field: {key}")
    cursor += 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    value, _ = json.JSONDecoder().raw_decode(text, cursor)
    return value


def _load_development_only(manifest_text: str) -> tuple[np.ndarray, list[str], Any, Any, Any]:
    development_index = np.asarray(
        _manifest_field(manifest_text, "development_indices"), dtype=int
    )
    if development_index.ndim != 1 or len(development_index) != EXPECTED_DEV_ROWS:
        raise RuntimeError("Unexpected development_indices shape/size")
    if (development_index < 0).any() or len(np.unique(development_index)) != len(development_index):
        raise RuntimeError("development_indices must be non-negative and unique")

    contract = _manifest_field(manifest_text, "input_contract")
    baseline_features = list(contract["baseline_feature_names"])
    age_features = list(_manifest_field(manifest_text, "age_experimental_input_features"))
    if baseline_features != baseline_feature_names():
        raise RuntimeError("Manifest input contract disagrees with the baseline preprocessor")
    if not set(baseline_features) <= set(age_features):
        raise RuntimeError("Age variant feature list disagrees with the baseline contract")

    keep = set(development_index.tolist())
    needed_columns = sorted(set(baseline_features) | set(age_features) | {TARGET})

    def _skip_line(line_number: int) -> bool:
        # line 0 is the header; data row i lives on line i+1.
        return line_number != 0 and (line_number - 1) not in keep

    # The ONLY read of the source data. Non-development rows are skipped by the
    # CSV reader itself and never enter a DataFrame, Series or any statistic.
    frame = pd.read_csv(DATA_PATH, skiprows=_skip_line, usecols=needed_columns)
    if len(frame) != EXPECTED_DEV_ROWS:
        raise RuntimeError(
            f"Development-only read produced {len(frame)} rows, expected {EXPECTED_DEV_ROWS}"
        )

    y = frame[TARGET].astype(int).reset_index(drop=True)
    X = frame.drop(columns=[column for column in DROP_COLUMNS if column in frame.columns]).copy()

    # Exact deterministic recoding from common.load_raw().
    X["Age"] = X["Age"].replace(0, np.nan)
    X["MonthClaimed"] = X["MonthClaimed"].replace("0", np.nan)
    X["DayOfWeekClaimed"] = X["DayOfWeekClaimed"].replace("0", np.nan)
    X = X.reset_index(drop=True)

    # Rows were read in file order (ascending original index). Reorder into the
    # exact development_index order, matching X_full.iloc[development_index]
    # in the original script even if the manifest order were not sorted.
    order = np.argsort(np.argsort(development_index))
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)

    X_dev = X[baseline_features].reset_index(drop=True)
    X_dev_age = X[age_features].reset_index(drop=True)
    if list(X_dev.columns) != baseline_features or list(X_dev_age.columns) != age_features:
        raise RuntimeError("Development feature frames do not match the declared contracts")
    return development_index, baseline_features, X_dev, X_dev_age, y


# ---------------------------------------------------------------------------
# Candidate construction and exact-definition verification
# ---------------------------------------------------------------------------
def _build_candidates(
    searches: dict[str, dict[str, Any]], X_dev: Any, X_dev_age: Any
) -> dict[str, tuple[Any, Any, str, dict[str, Any]]]:
    rf_params = dict(searches["random_forest_contract_23"]["best_params"])
    et_params = dict(searches["extra_trees_contract_23"]["best_params"])
    hgb_params = dict(searches["hist_gradient_boosting_contract_23"]["best_params"])
    lr_params = dict(searches["logistic_regression_contract_23"]["best_params"])
    et_params.setdefault("n_jobs", 1)  # exactly search_models.py line 200

    # ET/HGB/LR intentionally keep the original script's omission of an
    # explicit random_state in the final candidate estimators. We must mirror
    # the original definitions exactly rather than "fix" them here.
    return {
        "rf_baseline_config": (
            make_pipeline(make_rf(BASELINE_RF_PARAMS), "contract_23"),
            X_dev,
            "contract_23",
            dict(BASELINE_RF_PARAMS),
        ),
        "rf_previous_candidate": (
            make_pipeline(make_rf(PREVIOUS_CANDIDATE_PARAMS), "contract_23"),
            X_dev,
            "contract_23",
            dict(PREVIOUS_CANDIDATE_PARAMS),
        ),
        "rf_tuned_contract_23": (
            make_pipeline(make_rf(rf_params), "contract_23"),
            X_dev,
            "contract_23",
            rf_params,
        ),
        "rf_tuned_no_vehicle_category": (
            make_pipeline(make_rf(rf_params), "no_vehicle_category"),
            X_dev,
            "no_vehicle_category",
            rf_params,
        ),
        "rf_tuned_with_age_experimental": (
            make_pipeline(make_rf(rf_params), "with_age"),
            X_dev_age,
            "with_age",
            rf_params,
        ),
        "extra_trees_tuned": (
            make_pipeline(ExtraTreesClassifier(**et_params), "contract_23"),
            X_dev,
            "contract_23",
            et_params,
        ),
        "hist_gradient_boosting_tuned": (
            make_pipeline(HistGradientBoostingClassifier(**hgb_params), "contract_23"),
            X_dev,
            "contract_23",
            hgb_params,
        ),
        "logistic_regression_tuned": (
            make_pipeline(LogisticRegression(**lr_params), "contract_23"),
            X_dev,
            "contract_23",
            lr_params,
        ),
    }


def _verify_candidate_definitions(
    candidates: dict[str, tuple[Any, Any, str, dict[str, Any]]],
    searches: dict[str, dict[str, Any]],
) -> None:
    """Prove each pipeline matches search_models.py lines 204-237 structurally."""
    rf_params = dict(searches["random_forest_contract_23"]["best_params"])
    et_params = dict(searches["extra_trees_contract_23"]["best_params"])
    et_params.setdefault("n_jobs", 1)
    hgb_params = dict(searches["hist_gradient_boosting_contract_23"]["best_params"])
    lr_params = dict(searches["logistic_regression_contract_23"]["best_params"])

    specs: dict[str, tuple[str, str, dict[str, Any], type]] = {
        "rf_baseline_config": ("contract_23", "RandomForestClassifier", dict(BASELINE_RF_PARAMS), RandomForestClassifier),
        "rf_previous_candidate": ("contract_23", "RandomForestClassifier", dict(PREVIOUS_CANDIDATE_PARAMS), RandomForestClassifier),
        "rf_tuned_contract_23": ("contract_23", "RandomForestClassifier", rf_params, RandomForestClassifier),
        "rf_tuned_no_vehicle_category": ("no_vehicle_category", "RandomForestClassifier", rf_params, RandomForestClassifier),
        "rf_tuned_with_age_experimental": ("with_age", "RandomForestClassifier", rf_params, RandomForestClassifier),
        "extra_trees_tuned": ("contract_23", "ExtraTreesClassifier", et_params, ExtraTreesClassifier),
        "hist_gradient_boosting_tuned": ("contract_23", "HistGradientBoostingClassifier", hgb_params, HistGradientBoostingClassifier),
        "logistic_regression_tuned": ("contract_23", "LogisticRegression", lr_params, LogisticRegression),
    }
    if tuple(candidates) != CANDIDATE_ORDER or set(specs) != set(CANDIDATE_ORDER):
        raise RuntimeError("Candidate set/order does not match search_models.py")

    for name, (pipeline, features, variant, params) in candidates.items():
        expected_variant, expected_class_name, expected_params, expected_class = specs[name]
        if variant != expected_variant:
            raise RuntimeError(f"{name}: variant mismatch")
        if params != expected_params:
            raise RuntimeError(f"{name}: params do not come from the declared source")

        if list(pipeline.named_steps) != ["preprocess", "model"]:
            raise RuntimeError(f"{name}: pipeline steps mismatch")
        model = pipeline.named_steps["model"]
        if type(model).__name__ != expected_class_name:
            raise RuntimeError(f"{name}: estimator class mismatch")
        constructor_params = dict(expected_params)
        if expected_class is RandomForestClassifier:
            defaults = dict(BASELINE_RF_PARAMS)
            defaults.update(constructor_params)
            defaults.setdefault("n_jobs", 1)
            constructor_params = defaults
        expected_model = expected_class(**constructor_params)
        if model.get_params() != expected_model.get_params():
            raise RuntimeError(f"{name}: estimator hyperparameters mismatch original definition")

        preprocessor = pipeline.named_steps["preprocess"]
        if not isinstance(preprocessor, ColumnTransformer):
            raise RuntimeError(f"{name}: preprocessor type mismatch")
        if (
            preprocessor.remainder != "drop"
            or preprocessor.sparse_threshold != 0.0
            or preprocessor.verbose_feature_names_out is not False
        ):
            raise RuntimeError(f"{name}: ColumnTransformer configuration mismatch")
        if [item[0] for item in preprocessor.transformers] != ["num", "cat"]:
            raise RuntimeError(f"{name}: transformer order mismatch")

        numeric_pipeline = preprocessor.transformers[0][1]
        categorical_pipeline = preprocessor.transformers[1][1]
        if not isinstance(numeric_pipeline, Pipeline) or [
            step[0] for step in numeric_pipeline.steps
        ] != ["imputer", "scaler"]:
            raise RuntimeError(f"{name}: numeric pipeline mismatch")
        if not isinstance(categorical_pipeline, Pipeline) or [
            step[0] for step in categorical_pipeline.steps
        ] != ["imputer", "encoder"]:
            raise RuntimeError(f"{name}: categorical pipeline mismatch")
        numeric_imputer = numeric_pipeline.named_steps["imputer"]
        numeric_scaler = numeric_pipeline.named_steps["scaler"]
        categorical_imputer = categorical_pipeline.named_steps["imputer"]
        categorical_encoder = categorical_pipeline.named_steps["encoder"]
        if not isinstance(numeric_imputer, SimpleImputer) or numeric_imputer.strategy != "median":
            raise RuntimeError(f"{name}: numeric imputer mismatch")
        if not isinstance(numeric_scaler, StandardScaler):
            raise RuntimeError(f"{name}: numeric scaler mismatch")
        if not isinstance(categorical_imputer, SimpleImputer) or categorical_imputer.strategy != "most_frequent":
            raise RuntimeError(f"{name}: categorical imputer mismatch")
        if (
            not isinstance(categorical_encoder, OneHotEncoder)
            or categorical_encoder.handle_unknown != "ignore"
            or categorical_encoder.sparse_output is not False
        ):
            raise RuntimeError(f"{name}: categorical encoder mismatch")

        expected_input, expected_used = feature_variant(variant)
        if list(preprocessor.input_feature_names_) != expected_input:
            raise RuntimeError(f"{name}: declared input features mismatch")
        if list(preprocessor.transformers[0][2]) != [
            column for column in expected_used if column in NUMERIC_COLUMNS
        ]:
            raise RuntimeError(f"{name}: numeric columns mismatch")
        if list(preprocessor.transformers[1][2]) != [
            column for column in expected_used if column not in NUMERIC_COLUMNS
        ]:
            raise RuntimeError(f"{name}: categorical columns mismatch")
        if list(features.columns) != expected_input:
            raise RuntimeError(f"{name}: feature frame does not match the declared contract")
    print("VERIFIED definitions: all 8 pipelines match search_models.py", flush=True)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def _expected_keys(name: str) -> set[str]:
    keys = {"y_development", f"{name}__oof"}
    for fold in range(1, N_FOLDS + 1):
        keys.add(f"{name}__fold_{fold:02d}_indices")
        keys.add(f"{name}__fold_{fold:02d}_proba")
    return keys


def _candidate_payload(
    name: str, evaluation: dict[str, Any], y_dev: Any
) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {"y_development": y_dev.to_numpy(dtype=int)}
    payload[f"{name}__oof"] = evaluation["oof_probability"]
    for fold, (probability, validation_index) in enumerate(
        zip(evaluation["fold_probabilities"], evaluation["fold_validation_indices"]), start=1
    ):
        payload[f"{name}__fold_{fold:02d}_indices"] = np.asarray(validation_index, dtype=int)
        payload[f"{name}__fold_{fold:02d}_proba"] = np.asarray(probability, dtype=float)
    return payload


def _load_checkpoint(name: str, fingerprint: str, y_dev: Any) -> dict[str, Any] | None:
    meta_path = CHECKPOINT_DIR / f"{name}.json"
    npz_path = CHECKPOINT_DIR / f"{name}.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA or meta.get("name") != name:
        raise RuntimeError(f"Incompatible checkpoint metadata: {meta_path}")
    if meta.get("fingerprint") != fingerprint:
        raise RuntimeError(
            f"Checkpoint for {name} was produced with different inputs/params; "
            "refusing to mix runs. Review or remove that checkpoint explicitly."
        )

    with np.load(npz_path, allow_pickle=False) as data:
        missing = _expected_keys(name) - set(data.files)
        if missing:
            raise RuntimeError(f"Checkpoint {npz_path} is missing keys: {sorted(missing)}")
        if not np.array_equal(data["y_development"], y_dev.to_numpy(dtype=int)):
            raise RuntimeError(f"Checkpoint {npz_path} has a different development target vector")
        if data[f"{name}__oof"].shape != (EXPECTED_DEV_ROWS,):
            raise RuntimeError(f"Checkpoint {npz_path} has an unexpected OOF shape")
        for fold in range(1, N_FOLDS + 1):
            indices = data[f"{name}__fold_{fold:02d}_indices"]
            probabilities = data[f"{name}__fold_{fold:02d}_proba"]
            if indices.ndim != 1 or probabilities.shape != indices.shape:
                raise RuntimeError(f"Checkpoint {npz_path} fold {fold} has inconsistent shapes")
    return meta["entry"]


def _verify_logged(name: str, entry: dict[str, Any]) -> None:
    expected = LOGGED_METRICS.get(name)
    if expected is None:
        return
    metrics = entry["mean_std_at_0.5"]
    observed = {
        "pr_auc_mean": metrics["pr_auc"]["mean"],
        "pr_auc_std": metrics["pr_auc"]["std"],
        "roc_auc_mean": metrics["roc_auc"]["mean"],
        "f1_mean": metrics["f1"]["mean"],
    }
    deltas = {key: abs(observed[key] - value) for key, value in expected.items()}
    worst = max(deltas.values())
    if worst > LOG_TOLERANCE:
        raise RuntimeError(
            f"{name} does not reproduce the logged CV metrics; "
            f"max delta={worst:.6f} > tolerance={LOG_TOLERANCE}. "
            f"Observed={observed}; logged={expected}"
        )
    print(f"  VERIFIED against 21:15 log: max_delta={worst:.6f}", flush=True)


# ---------------------------------------------------------------------------
# Resumable canonical artifact publication
# ---------------------------------------------------------------------------
def _publish_file(staged: Path, final: Path, expected_hash: str) -> None:
    if final.exists():
        if sha256(final) != expected_hash:
            raise RuntimeError(
                f"Refusing to overwrite {final}: existing content differs from the staged artifact"
            )
        return
    if not staged.exists():
        raise RuntimeError(f"Neither staged artifact {staged} nor final artifact {final} exists")
    os.replace(staged, final)  # atomic rename on the same filesystem


def _assemble_canonical(
    completed: dict[str, dict[str, Any]], source_hashes: dict[str, str]
) -> None:
    if set(completed) != set(CANDIDATE_ORDER):
        raise RuntimeError("Not all eight candidates are available; canonical artifacts not written")

    if CANONICAL_MANIFEST_PATH.exists():
        manifest = json.loads(CANONICAL_MANIFEST_PATH.read_text(encoding="utf-8"))
        for path, key in (
            (NPZ_PATH, "cv_fold_predictions_sha256"),
            (COMPARISON_PATH, "cv_comparison_sha256"),
        ):
            if not path.exists() or sha256(path) != manifest[key]:
                raise RuntimeError(f"Committed artifact failed hash verification: {path}")
        print("Canonical artifacts already committed and verified; nothing to do.", flush=True)
        return

    if STAGED_READY.exists():
        ready = json.loads(STAGED_READY.read_text(encoding="utf-8"))
        if ready.get("schema") != SCHEMA or set(ready.get("candidates", [])) != set(CANDIDATE_ORDER):
            raise RuntimeError("Incompatible canonical staging marker")
        pairs = (
            (STAGED_NPZ, NPZ_PATH, ready["cv_fold_predictions_sha256"]),
            (STAGED_JSON, COMPARISON_PATH, ready["cv_comparison_sha256"]),
        )
        for staged, final, expected_hash in pairs:
            if staged.exists() and sha256(staged) != expected_hash:
                raise RuntimeError(f"Staged artifact failed hash verification: {staged}")
            if not staged.exists() and (not final.exists() or sha256(final) != expected_hash):
                raise RuntimeError(f"Published artifact failed hash verification: {final}")
        print("Resuming canonical publication from existing staging marker.", flush=True)
    else:
        payload: dict[str, np.ndarray] = {}
        y_reference: np.ndarray | None = None
        for name in CANDIDATE_ORDER:
            with np.load(CHECKPOINT_DIR / f"{name}.npz", allow_pickle=False) as data:
                y = data["y_development"]
                if y_reference is None:
                    y_reference = y.copy()
                elif not np.array_equal(y, y_reference):
                    raise RuntimeError(f"Checkpoint {name} disagrees on y_development")
                for key in data.files:
                    if key == "y_development":
                        continue
                    if key in payload:
                        raise RuntimeError(f"Duplicate NPZ key across checkpoints: {key}")
                    payload[key] = data[key].copy()
        if y_reference is None:
            raise RuntimeError("No checkpoint data available")
        payload = {"y_development": y_reference, **payload}

        # Mirrors search_models.py lines 239-247 exactly. Provenance lives in
        # the staging marker / final manifest, not in the canonical artifact.
        comparison: dict[str, Any] = {
            "created_with": "experiments/rf_v2/search_models.py",
            "development_rows": EXPECTED_DEV_ROWS,
            "holdout_used": False,
            "cv": CV_SPEC,
            "threshold_for_cv_table": THRESHOLD,
            "candidates": {name: completed[name] for name in CANDIDATE_ORDER},
            "environment": environment_info(),
        }

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        _write_npz_atomic(STAGED_NPZ, payload)
        _write_json_atomic(STAGED_JSON, comparison)
        ready = {
            "schema": SCHEMA,
            "resumed_by": "experiments/rf_v2/resume_cv_evaluation.py",
            "candidates": list(CANDIDATE_ORDER),
            "source_hashes": source_hashes,
            "cv_comparison_sha256": sha256(STAGED_JSON),
            "cv_fold_predictions_sha256": sha256(STAGED_NPZ),
            "holdout_used": False,
            "finalize_and_report_invoked": False,
        }
        _write_json_atomic(STAGED_READY, ready)  # intent marker: staging is complete
        print("Canonical artifacts staged with a ready marker.", flush=True)

    # Publication order: NPZ, JSON, final manifest. Each step is an atomic
    # rename, and each is skipped if the already-published copy has the exact
    # staged hash. An interruption after either rename is therefore resumable.
    _publish_file(STAGED_NPZ, NPZ_PATH, ready["cv_fold_predictions_sha256"])
    _publish_file(STAGED_JSON, COMPARISON_PATH, ready["cv_comparison_sha256"])
    if CANONICAL_MANIFEST_PATH.exists():
        return
    _write_json_atomic(
        CANONICAL_MANIFEST_PATH,
        {**ready, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
    )
    print("\nWrote: experiments/rf_v2/cv_comparison.json", flush=True)
    print("Wrote: experiments/rf_v2/cv_fold_predictions.npz", flush=True)
    print("Wrote: experiments/rf_v2/resume_checkpoints/canonical_manifest.json", flush=True)


def main() -> None:
    manifest_text = SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("holdout_used") is not False:
        raise RuntimeError("search_summary.json does not certify holdout_used=false")
    if int(summary["development_rows"]) != EXPECTED_DEV_ROWS:
        raise RuntimeError("Unexpected development_rows in search_summary.json")
    searches = {item["search_name"]: item for item in summary["searches"]}
    if tuple(searches) != SEARCH_NAMES:
        raise RuntimeError(f"Unexpected search set/order: {tuple(searches)}")
    for name in SEARCH_NAMES:
        if not searches[name].get("best_params"):
            raise RuntimeError(f"Missing best_params for {name}; cannot skip searches")

    development_index, baseline_features, X_dev, X_dev_age, y_dev = _load_development_only(
        manifest_text
    )
    if len(development_index) != len(y_dev):
        raise RuntimeError("Development index / target length mismatch")

    declared_data_path = str(_manifest_field(manifest_text, "data_path")).replace("\\", "/")
    actual_data_path = DATA_PATH.relative_to(DATA_PATH.parents[3]).as_posix()
    if declared_data_path != actual_data_path:
        raise RuntimeError("Manifest data_path does not match common.DATA_PATH")

    source_files = {
        "data_csv": DATA_PATH,
        "split_manifest": SPLIT_MANIFEST_PATH,
        "search_summary": SUMMARY_PATH,
        "prepare_split_py": EXPERIMENT_DIR / "prepare_split.py",
        "common_py": EXPERIMENT_DIR / "common.py",
        "search_models_py": EXPERIMENT_DIR / "search_models.py",
        "resume_cv_evaluation_py": Path(__file__).resolve(),
        "baseline_preprocessor": BASELINE_DIR / "preprocessor.pkl",
    }
    source_hashes = {key: sha256(path) for key, path in source_files.items()}
    if source_hashes["data_csv"] != _manifest_field(manifest_text, "data_sha256"):
        raise RuntimeError("DATA_PATH SHA-256 does not match split_manifest.json data_sha256")
    candidates = _build_candidates(searches, X_dev, X_dev_age)
    _verify_candidate_definitions(candidates, searches)
    cv = make_cv()  # identical to search_models.py: 5 folds x 3 repeats, seed 42
    completed: dict[str, dict[str, Any]] = {}

    for name, (pipeline, features, variant, params) in candidates.items():
        fingerprint = _fingerprint(
            {
                "schema": SCHEMA,
                "name": name,
                "variant": variant,
                "params": params,
                "cv": CV_SPEC,
                "threshold": THRESHOLD,
                "development_rows": EXPECTED_DEV_ROWS,
                **source_hashes,
            }
        )
        entry = _load_checkpoint(name, fingerprint, y_dev)
        if entry is None:
            print(f"\n--- CV EVALUATION: {name} ---", flush=True)
            started = time.perf_counter()
            evaluation = evaluate_cv(pipeline, features, y_dev, cv, threshold=THRESHOLD)
            elapsed = time.perf_counter() - started
            entry = {
                # Match search_models.py:256-262: canonical label differs from the
                # internal feature_variant key used to build the pipeline.
                "variant": (
                    "with_age_experimental"
                    if name == "rf_tuned_with_age_experimental"
                    else variant
                ),
                "eligible_for_deployment": name != "rf_tuned_with_age_experimental",
                "mean_std_at_0.5": evaluation["mean_std"],
                "aggregate_oof_at_0.5": evaluation["aggregate"],
                "fold_metrics_at_0.5": evaluation["fold_metrics"],
                "elapsed_seconds": float(elapsed),
            }
            _write_npz_atomic(
                CHECKPOINT_DIR / f"{name}.npz", _candidate_payload(name, evaluation, y_dev)
            )
            _write_json_atomic(
                CHECKPOINT_DIR / f"{name}.json",
                {
                    "schema": SCHEMA,
                    "name": name,
                    "fingerprint": fingerprint,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "entry": entry,
                },
            )
            metrics = entry["mean_std_at_0.5"]
            print(
                f"  AP={metrics['pr_auc']['mean']:.4f} +/-{metrics['pr_auc']['std']:.4f} "
                f"ROC={metrics['roc_auc']['mean']:.4f} "
                f"F1@0.5={metrics['f1']['mean']:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )
        else:
            print(f"\n--- RESTORED CHECKPOINT: {name} ---", flush=True)

        if entry["eligible_for_deployment"] is not (name != "rf_tuned_with_age_experimental"):
            raise RuntimeError(f"{name}: deployment-eligibility flag mismatch")
        _verify_logged(name, entry)
        completed[name] = entry
        _write_json_atomic(
            PROGRESS_PATH,
            {"schema": SCHEMA, "completed": list(completed), "holdout_used": False},
        )

    if tuple(completed) != CANDIDATE_ORDER:
        raise RuntimeError("Candidate order mismatch; canonical artifacts not written")

    print("\nAll 8 candidates complete and verified. Assembling canonical artifacts.", flush=True)
    _assemble_canonical(completed, source_hashes)
    print("\nSTOP: finalize_and_report.py was not run and must not be chained here.", flush=True)


if __name__ == "__main__":
    main()
