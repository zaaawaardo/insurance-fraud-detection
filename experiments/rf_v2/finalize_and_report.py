"""Freeze the winner from development CV, then run one final holdout evaluation.

Strict protocol enforced here:
- Development data only is loaded before the freeze. Holdout indices, rows and
  labels are not read until after the frozen configuration and saved winner
  artifacts have been written.
- The threshold is fixed at 0.50; no threshold search is performed.
- Only the frozen winner is evaluated on the holdout, exactly once.
- Existing candidate artifacts are never overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from common import (
    BASELINE_RF_PARAMS,
    CANDIDATE_DIR,
    DATA_PATH,
    EXPERIMENT_DIR,
    PREVIOUS_CANDIDATE_PARAMS,
    SPLIT_MANIFEST_PATH,
    TARGET,
    binary_metrics,
    environment_info,
    make_pipeline,
    make_rf,
    metrics_from_folds,
    sha256,
    write_json,
)

FINAL_THRESHOLD = 0.50

OUTPUT_FILES = (
    "frozen_configuration.json",
    "pipeline.pkl",
    "preprocessor.pkl",
    "threshold.pkl",
    "best_hyperparameters.json",
    "feature_names.json",
    "holdout_predictions.csv",
    "threshold_selection.json",
    "evaluation_metrics.json",
    "training_configuration.json",
    "reproducibility.json",
    "final_report.md",
    "final_report.json",
)

SENTINELS = (
    ("Age", 0),
    ("MonthClaimed", "0"),
    ("DayOfWeekClaimed", "0"),
)


def _manifest_field(text: str, key: str) -> Any:
    """Decode ONE named JSON field without materializing unrelated fields."""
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


def _assert_no_outputs() -> None:
    """Refuse to run if any candidate output file already exists."""
    existing = [CANDIDATE_DIR / name for name in OUTPUT_FILES if (CANDIDATE_DIR / name).exists()]
    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing candidate artifacts: "
            + ", ".join(str(path) for path in existing)
        )


def _read_rows(index: np.ndarray, columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Read only the requested CSV row positions, in the manifest's index order.

    The CSV reader itself skips every non-requested line, so excluded rows never
    enter a DataFrame or a statistic. Deterministic sentinel recoding mirrors
    common.load_raw() without fitting any state.
    """
    index = np.asarray(index, dtype=int)
    if index.ndim != 1:
        raise RuntimeError("Row indices must be one-dimensional")
    if (index < 0).any() or len(np.unique(index)) != len(index):
        raise RuntimeError("Row indices must be non-negative and unique")

    keep = set(index.tolist())

    def _skip_line(line_number: int) -> bool:
        # Line 0 is the header; data row i lives on line i+1.
        return line_number != 0 and (line_number - 1) not in keep

    frame = pd.read_csv(DATA_PATH, skiprows=_skip_line, usecols=sorted(set(columns) | {TARGET}))
    if len(frame) != len(index):
        raise RuntimeError(
            f"Filtered read produced {len(frame)} rows, expected {len(index)}"
        )
    y = frame[TARGET].astype(int)
    X = frame[columns].copy()
    for column, sentinel in SENTINELS:
        if column in X.columns:
            X[column] = X[column].replace(sentinel, np.nan)
    order = np.argsort(np.argsort(index))
    return X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_params(name: str, summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    search_map = {
        "rf_tuned_contract_23": "random_forest_contract_23",
        "rf_tuned_no_vehicle_category": "random_forest_contract_23",
        "rf_tuned_with_age_experimental": "random_forest_contract_23",
        "extra_trees_tuned": "extra_trees_contract_23",
        "hist_gradient_boosting_tuned": "hist_gradient_boosting_contract_23",
        "logistic_regression_tuned": "logistic_regression_contract_23",
    }
    if name == "rf_baseline_config":
        return dict(BASELINE_RF_PARAMS)
    if name == "rf_previous_candidate":
        return dict(PREVIOUS_CANDIDATE_PARAMS)
    return dict(summaries[search_map[name]])


def build_estimator(name: str, params: dict[str, Any]) -> Any:
    params = dict(params)
    if name.startswith("rf_"):
        return make_rf(params)
    if name == "extra_trees_tuned":
        params.setdefault("n_jobs", 1)
        return ExtraTreesClassifier(**params)
    if name == "hist_gradient_boosting_tuned":
        return HistGradientBoostingClassifier(**params)
    if name == "logistic_regression_tuned":
        return LogisticRegression(**params)
    raise ValueError(f"Unknown candidate: {name}")


def candidate_variant(name: str) -> str:
    if name == "rf_tuned_with_age_experimental":
        return "with_age"
    if name == "rf_tuned_no_vehicle_category":
        return "no_vehicle_category"
    return "contract_23"


def collect_fold_predictions(payload: Any, name: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    probabilities = []
    indices = []
    for fold in range(1, 16):
        probabilities.append(payload[f"{name}__fold_{fold:02d}_proba"])
        indices.append(payload[f"{name}__fold_{fold:02d}_indices"])
    return probabilities, indices


def markdown_report(report: dict[str, Any]) -> str:
    def fmt(value: float) -> str:
        return f"{value:.4f}"

    winner = report["frozen"]["winner"]
    winner_metrics = report["holdout_results"][winner]
    claim = report["improvement_claimed"]

    lines: list[str] = []
    lines.append("# RF v2 Improvement Report")
    lines.append("")
    lines.append("## 1. Frozen winner on the holdout")
    lines.append("")
    lines.append(
        f"`{winner}` was frozen from development CV only and evaluated on the "
        f"untouched holdout exactly once, at fixed threshold "
        f"{report['frozen']['winner_threshold']:.2f}: accuracy "
        f"{fmt(winner_metrics['accuracy'])}, precision "
        f"{fmt(winner_metrics['precision'])}, recall "
        f"{fmt(winner_metrics['recall'])}, F1 {fmt(winner_metrics['f1'])}, "
        f"ROC-AUC {fmt(winner_metrics['roc_auc'])}, PR-AUC "
        f"{fmt(winner_metrics['pr_auc'])}, MCC {fmt(winner_metrics['mcc'])}, "
        f"Brier {fmt(winner_metrics['brier'])}."
    )
    lines.append(
        "Confusion matrix `[[TN FP], [FN TP]]`: "
        f"{winner_metrics['confusion_matrix']}"
    )
    lines.append("")
    lines.append("## 2. Improvements made")
    lines.append("")
    lines.append(
        "Preprocessing and model were placed in a single sklearn Pipeline. "
        "Imputation, numeric scaling and one-hot encoding are fitted only on "
        "development data / training folds. The 23-feature deployed input "
        "contract is preserved. Deterministic sentinel recoding was applied "
        "before splitting."
    )
    lines.append("")
    lines.append("## 3. Best hyperparameters")
    lines.append("")
    lines.append(f"Selected candidate: `{winner}`")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report["frozen"]["winner_params"], indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## 4. Cross-validation results")
    lines.append("")
    lines.append("RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42.")
    lines.append("")
    lines.append("| Candidate | CV PR-AUC mean | PR-AUC std | ROC-AUC mean | F1@0.5 mean | Eligible |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for name, info in report["cv_comparison_for_report"].items():
        metrics = info["mean_std_at_0.5"]
        lines.append(
            f"| {name} | {fmt(metrics['pr_auc']['mean'])} | "
            f"{fmt(metrics['pr_auc']['std'])} | {fmt(metrics['roc_auc']['mean'])} | "
            f"{fmt(metrics['f1']['mean'])} | {info['eligible_for_deployment']} |"
        )
    lines.append("")
    lines.append("## 5. Threshold explanation")
    lines.append("")
    lines.append(
        f"A fixed threshold of {FINAL_THRESHOLD:.2f} was pre-registered and used "
        "for every development OOF metric and for the single holdout evaluation. "
        "No OOF maximum-F1 threshold search was performed, and no holdout result "
        "influenced any selection."
    )
    lines.append("")
    lines.append("| Candidate | OOF threshold | OOF precision | OOF recall | OOF F1 | OOF FPR | OOF FNR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, info in report["threshold_selection"].items():
        lines.append(
            f"| {name} | {info['threshold']:.2f} | {fmt(info['precision'])} | "
            f"{fmt(info['recall'])} | {fmt(info['f1'])} | {fmt(info['fpr'])} | "
            f"{fmt(info['fnr'])} |"
        )
    lines.append("")
    lines.append("## 6. Confusion matrix")
    lines.append("")
    lines.append(
        f"Holdout confusion matrix for `{winner}` at the fixed threshold "
        f"{FINAL_THRESHOLD:.2f}:"
    )
    lines.append("")
    (tn, fp), (fn, tp) = winner_metrics["confusion_matrix"]
    lines.append(f"| TN | FP | FN | TP |")
    lines.append("|---:|---:|---:|---:|")
    lines.append(f"| {tn} | {fp} | {fn} | {tp} |")
    lines.append("")
    lines.append("## 7. Independent holdout results")
    lines.append("")
    lines.append("| Candidate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Specificity | MCC | Brier |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| {winner} | {fmt(winner_metrics['accuracy'])} | "
        f"{fmt(winner_metrics['precision'])} | {fmt(winner_metrics['recall'])} | "
        f"{fmt(winner_metrics['f1'])} | {fmt(winner_metrics['roc_auc'])} | "
        f"{fmt(winner_metrics['pr_auc'])} | {fmt(winner_metrics['specificity'])} | "
        f"{fmt(winner_metrics['mcc'])} | {fmt(winner_metrics['brier'])} |"
    )
    lines.append("")
    lines.append(
        f"Holdout rows: {report['holdout']['rows']}; fraud cases: "
        f"{report['holdout']['fraud']}."
    )
    lines.append("")
    lines.append("## 8. Baseline vs improved model comparison")
    lines.append("")
    lines.append(
        "No comparative improvement claim is made from this run: only the frozen "
        "winner was evaluated on the holdout. The development-only comparison of "
        "all eight candidates remains in `experiments/rf_v2/cv_comparison.json`."
    )
    lines.append("")
    lines.append(
        "Improvement claimed: **"
        + ("not evaluated" if claim is None else str(claim))
        + "**"
    )
    lines.append("")
    lines.append("## 9. Potential data leakage issues")
    lines.append("")
    for item in report["leakage_notes"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 10. Limitations and recommendations")
    lines.append("")
    for item in report["limitations_and_recommendations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Files created")
    lines.append("")
    for path in report["files_created"]:
        lines.append(f"- `{path}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    _assert_no_outputs()

    manifest_text = SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
    development_index = np.asarray(
        _manifest_field(manifest_text, "development_indices"), dtype=int
    )
    baseline_features = list(
        _manifest_field(manifest_text, "input_contract")["baseline_feature_names"]
    )
    holdout_random_state = _manifest_field(manifest_text, "random_state")
    holdout_size = _manifest_field(manifest_text, "holdout_size")
    overlap_note = _manifest_field(manifest_text, "old_inspected_test_overlap")

    search_summary = load_json(EXPERIMENT_DIR / "search_summary.json")
    comparison = load_json(EXPERIMENT_DIR / "cv_comparison.json")
    payload = np.load(EXPERIMENT_DIR / "cv_fold_predictions.npz", allow_pickle=False)

    # Development-only read. Holdout indices, rows and labels are not touched here.
    X_dev, y_dev = _read_rows(development_index, baseline_features)

    summaries = {
        search["search_name"]: search["best_params"]
        for search in search_summary["searches"]
    }

    # Select winner from development CV only. With the completed CV results this
    # resolves to rf_tuned_contract_23.
    eligible = {
        name: info
        for name, info in comparison["candidates"].items()
        if info["eligible_for_deployment"]
    }
    winner = sorted(
        eligible.items(),
        key=lambda item: (
            -item[1]["mean_std_at_0.5"]["pr_auc"]["mean"],
            item[1]["mean_std_at_0.5"]["pr_auc"]["std"],
            -item[1]["mean_std_at_0.5"]["roc_auc"]["mean"],
        ),
    )[0][0]
    winner_variant = candidate_variant(winner)
    winner_params = safe_params(winner, summaries)

    # Fixed-threshold development OOF metrics; no threshold is selected here.
    threshold_selection: dict[str, Any] = {}
    cv_threshold_metrics: dict[str, Any] = {}
    for name in comparison["candidates"]:
        oof_probability = payload[f"{name}__oof"]
        selected = binary_metrics(y_dev, oof_probability, FINAL_THRESHOLD)
        selected.pop("confusion_matrix", None)
        selected["threshold"] = FINAL_THRESHOLD
        threshold_selection[name] = selected
        fold_probabilities, fold_indices = collect_fold_predictions(payload, name)
        cv_threshold_metrics[name] = metrics_from_folds(
            fold_probabilities, fold_indices, y_dev, FINAL_THRESHOLD
        )

    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    frozen = {
        "status": "FROZEN_BEFORE_HOLDOUT_ACCESS",
        "winner": winner,
        "winner_variant": winner_variant,
        "winner_params": winner_params,
        "winner_threshold": FINAL_THRESHOLD,
        "winner_selection_rule": (
            "Highest mean CV PR-AUC among deployment-eligible candidates with the "
            "23-feature input contract; ties broken by lower PR-AUC std then higher ROC-AUC."
        ),
        "threshold_objective": (
            "Pre-registered fixed threshold 0.50 applied to all development OOF "
            "metrics and to the single final holdout evaluation; no OOF threshold search."
        ),
        "improvement_claim_rule": (
            "No comparative improvement claim is made from this run: only the frozen "
            "winner is evaluated on the holdout. Development CV comparisons remain in "
            "experiments/rf_v2/cv_comparison.json."
        ),
        "holdout_random_state": holdout_random_state,
        "cv": comparison["cv"],
        "input_contract_feature_count": len(baseline_features),
        "input_contract_feature_names": baseline_features,
        "environment": environment_info(),
    }
    write_json(CANDIDATE_DIR / "frozen_configuration.json", frozen)
    print("Frozen:", CANDIDATE_DIR / "frozen_configuration.json", flush=True)

    # Fit and save winner artifacts before any holdout access.
    winner_pipeline = make_pipeline(
        build_estimator(winner, winner_params), winner_variant
    )
    fitted_winner = clone(winner_pipeline).fit(X_dev, y_dev)
    fitted_preprocessor = fitted_winner.named_steps["preprocess"]

    joblib.dump(fitted_winner, CANDIDATE_DIR / "pipeline.pkl")
    joblib.dump(fitted_preprocessor, CANDIDATE_DIR / "preprocessor.pkl")
    joblib.dump(FINAL_THRESHOLD, CANDIDATE_DIR / "threshold.pkl")
    write_json(
        CANDIDATE_DIR / "best_hyperparameters.json",
        {
            "winner": winner,
            "params": winner_params,
            "source": "experiments/rf_v2/search_summary.json",
        },
    )
    write_json(
        CANDIDATE_DIR / "feature_names.json",
        {
            "input_feature_names": baseline_features,
            "input_feature_count": len(baseline_features),
            "variant": winner_variant,
            "used_feature_names": (
                [name for name in baseline_features if name != "VehicleCategory"]
                if winner_variant == "no_vehicle_category"
                else baseline_features
            ),
            "fitted_preprocessor_input_feature_names": list(
                getattr(fitted_preprocessor, "feature_names_in_", [])
            ),
            "transformed_feature_count": (
                len(fitted_preprocessor.get_feature_names_out())
                if hasattr(fitted_preprocessor, "get_feature_names_out")
                else None
            ),
        },
    )
    print("Frozen winner artifacts saved before holdout access.", flush=True)

    # From this point onward, and only here, holdout indices/rows/labels are read.
    holdout_index = np.asarray(
        _manifest_field(manifest_text, "holdout_indices"), dtype=int
    )
    X_holdout, y_holdout = _read_rows(holdout_index, baseline_features)
    probability = fitted_winner.predict_proba(X_holdout)[:, 1]

    holdout_results = {
        winner: {
            **binary_metrics(y_holdout, probability, FINAL_THRESHOLD),
            "description": (
                "Frozen winner evaluated once on the untouched holdout at fixed "
                "threshold 0.50; no selection used holdout data."
            ),
        }
    }

    predictions_frame = pd.DataFrame(
        {
            "row_index": holdout_index,
            "true_label": y_holdout.to_numpy(),
            f"{winner}__proba": probability,
            f"{winner}__pred": (probability >= FINAL_THRESHOLD).astype(int),
        }
    )
    predictions_frame.to_csv(CANDIDATE_DIR / "holdout_predictions.csv", index=False)

    write_json(
        CANDIDATE_DIR / "threshold_selection.json",
        {
            "objective": frozen["threshold_objective"],
            "fixed_threshold": FINAL_THRESHOLD,
            "use_of_holdout": False,
            "selected_thresholds": threshold_selection,
            "cv_metrics_at_fixed_threshold": cv_threshold_metrics,
        },
    )
    write_json(
        CANDIDATE_DIR / "evaluation_metrics.json",
        {
            "holdout_rows": int(len(y_holdout)),
            "holdout_fraud": int(y_holdout.sum()),
            "holdout_results": holdout_results,
            "improvement_claimed": None,
            "evaluation_note": (
                "Only the frozen winner was evaluated on the holdout, once, at the "
                "pre-registered fixed threshold 0.50."
            ),
        },
    )
    write_json(
        CANDIDATE_DIR / "training_configuration.json",
        {
            "split_manifest": str(SPLIT_MANIFEST_PATH.relative_to(EXPERIMENT_DIR.parents[2])),
            "holdout_random_state": holdout_random_state,
            "holdout_size": holdout_size,
            "cv": comparison["cv"],
            "search_summary": "experiments/rf_v2/search_summary.json",
            "rf_search_iterations": search_summary["searches"][0]["n_iter"],
            "scoring": "average_precision",
            "winner": winner,
            "winner_params": winner_params,
            "threshold": FINAL_THRESHOLD,
            "preprocessing": {
                "numeric": ["median imputer", "StandardScaler"],
                "categorical": ["most_frequent imputer", "OneHotEncoder(handle_unknown='ignore')"],
                "sparse_output": False,
                "fitted_inside_cv_folds": True,
                "deterministic_sentinel_recoding_before_split": True,
            },
        },
    )
    reproducibility = {
        "environment": environment_info(),
        "hashes": {
            "data_csv": sha256(DATA_PATH),
            "split_manifest": sha256(SPLIT_MANIFEST_PATH),
            "search_summary": sha256(EXPERIMENT_DIR / "search_summary.json"),
            "cv_comparison": sha256(EXPERIMENT_DIR / "cv_comparison.json"),
            "cv_fold_predictions": sha256(EXPERIMENT_DIR / "cv_fold_predictions.npz"),
            "saved_candidate_pipeline": sha256(CANDIDATE_DIR / "pipeline.pkl"),
            "saved_candidate_preprocessor": sha256(CANDIDATE_DIR / "preprocessor.pkl"),
            "saved_candidate_threshold": sha256(CANDIDATE_DIR / "threshold.pkl"),
        },
        "random_states": {
            "holdout": holdout_random_state,
            "cv": 42,
            "searches": 42,
        },
    }
    write_json(CANDIDATE_DIR / "reproducibility.json", reproducibility)

    report = {
        "generated_with": "experiments/rf_v2/finalize_and_report.py",
        "frozen": frozen,
        "holdout": {
            "rows": int(len(y_holdout)),
            "fraud": int(y_holdout.sum()),
            "non_fraud": int((y_holdout == 0).sum()),
            "random_state": holdout_random_state,
            "overlap_with_old_test": overlap_note,
        },
        "cv_comparison_for_report": comparison["candidates"],
        "threshold_selection": threshold_selection,
        "holdout_results": holdout_results,
        "improvement_claimed": None,
        "leakage_notes": [
            "Imputation, scaling and one-hot encoding are fitted inside each CV fold via a Pipeline.",
            "Deterministic sentinel recoding (Age=0, MonthClaimed='0', DayOfWeekClaimed='0') was applied before splitting; it uses no fitted statistics.",
            "Post-investigation/identifier fields (PolicyNumber, Fault, RepNumber, PoliceReportFiled, WitnessPresent, AgentType, NumberOfSuppliments) were excluded.",
            "Development rows only are loaded before the freeze; holdout indices, rows and labels are read only after frozen configuration and winner artifacts are saved.",
            "Only the frozen winner is evaluated on the holdout, once, at fixed threshold 0.50; no threshold or candidate selection uses holdout data.",
        ],
        "limitations_and_recommendations": [
            "This holdout is a new random split from the same dataset, not independent future data. A truly independent evaluation needs later labeled claims.",
            f"The holdout contains only {int(y_holdout.sum())} fraud cases, so metric uncertainty is substantial.",
            "The Age experimental candidate is reported in CV but never eligible for deployment because it changes the 23-feature input contract.",
            "VehicleCategory is deterministic from PolicyType; the no-vehicle-category variant was tested in CV while preserving the 23-field input contract.",
            "Do not integrate the candidate into the dashboard until a stakeholder decision is made; the dashboard and predict.py remain untouched.",
            "Monitor calibration and drift after deployment; revisit the fixed threshold when new labeled data arrives.",
        ],
        "files_created": [
            f"models/candidates/random_forest_v2/{name}" for name in OUTPUT_FILES
        ],
    }
    report_path = CANDIDATE_DIR / "final_report.md"
    report_path.write_text(markdown_report(report), encoding="utf-8")
    write_json(CANDIDATE_DIR / "final_report.json", report)

    winner_holdout = holdout_results[winner]
    print("\nFrozen winner:", winner)
    print("Frozen threshold:", FINAL_THRESHOLD)
    print("Improvement claim: not evaluated (winner-only holdout evaluation)")
    print("\nHoldout metrics for frozen winner:")
    print(
        f"  {winner}: AP={winner_holdout['pr_auc']:.4f} "
        f"ROC={winner_holdout['roc_auc']:.4f} "
        f"F1@0.50={winner_holdout['f1']:.4f} "
        f"P={winner_holdout['precision']:.4f} R={winner_holdout['recall']:.4f}"
    )
    print("\nWrote candidate artifacts to:", CANDIDATE_DIR)
    print("Wrote report:", report_path)


if __name__ == "__main__":
    main()
