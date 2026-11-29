"""Stratified CV search and model-family comparison on development data only.

The reserved holdout is not loaded here. This script writes:
- experiments/rf_v2/search_summary.json
- experiments/rf_v2/cv_comparison.json
- experiments/rf_v2/cv_fold_predictions.npz
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV

from common import (
    BASELINE_RF_PARAMS,
    EXPERIMENT_DIR,
    PREVIOUS_CANDIDATE_PARAMS,
    SPLIT_MANIFEST_PATH,
    environment_info,
    evaluate_cv,
    feature_variant,
    load_raw,
    make_cv,
    make_pipeline,
    make_rf,
    write_json,
)

RF_SEARCH_ITERATIONS = 30
OTHER_SEARCH_ITERATIONS = 15

RF_PARAM_DISTRIBUTION = {
    "model__n_estimators": [200, 400, 600],
    "model__max_depth": [None, 10, 20, 30, 50],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8, 16],
    "model__max_features": ["sqrt", 0.3, 0.5, 1.0],
    "model__criterion": ["gini", "entropy", "log_loss"],
    "model__class_weight": [None, "balanced", "balanced_subsample"],
    "model__bootstrap": [True, False],
}

EXTRA_TREES_PARAM_DISTRIBUTION = dict(RF_PARAM_DISTRIBUTION)

HIST_GB_PARAM_DISTRIBUTION = {
    "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
    "model__max_iter": [100, 200, 300],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [10, 20, 40, 80],
    "model__l2_regularization": [0.0, 1.0, 10.0],
    "model__class_weight": [None, "balanced"],
    "model__early_stopping": [True],
}

LOGISTIC_PARAM_DISTRIBUTION = {
    "model__C": np.logspace(-3, 1, 12).tolist(),
    "model__class_weight": [None, "balanced"],
    "model__penalty": ["l2"],
    "model__solver": ["lbfgs"],
    "model__max_iter": [2000],
}


def clean_params(params: dict[str, Any]) -> dict[str, Any]:
    return {key.replace("model__", ""): value for key, value in params.items()}


def run_search(
    name: str,
    estimator: Any,
    param_distribution: dict[str, Any],
    X: Any,
    y: Any,
    n_iter: int,
    cv: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"\n=== SEARCH: {name} ({n_iter} candidates x 15 fits) ===", flush=True)
    started = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distribution,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=1,
        refit=False,
        verbose=1,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X, y)
    elapsed = time.perf_counter() - started

    results = search.cv_results_
    order = np.argsort(results["rank_test_score"])
    top = []
    for position in order[:10]:
        top.append(
            {
                "rank": int(results["rank_test_score"][position]),
                "params": clean_params(results["params"][position]),
                "mean_pr_auc": float(results["mean_test_score"][position]),
                "std_pr_auc": float(results["std_test_score"][position]),
            }
        )

    summary = {
        "search_name": name,
        "scoring": "average_precision",
        "cv": "RepeatedStratifiedKFold(5 folds x 3 repeats, random_state=42)",
        "n_iter": n_iter,
        "total_fits": int(len(results["params"]) * 15),
        "elapsed_seconds": float(elapsed),
        "best_params": clean_params(search.best_params_),
        "best_mean_pr_auc": float(search.best_score_),
        "top_10": top,
    }
    print(
        f"BEST {name}: AP={search.best_score_:.4f} params={summary['best_params']} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary, clean_params(search.best_params_)


def main() -> None:
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    development_index = np.asarray(manifest["development_indices"], dtype=int)

    _, X_full, y_full = load_raw()
    baseline_features = manifest["input_contract"]["baseline_feature_names"]
    X_contract = X_full[baseline_features].reset_index(drop=True)
    X_age = X_full[manifest["age_experimental_input_features"]].reset_index(drop=True)
    y_dev = y_full.iloc[development_index].reset_index(drop=True)
    X_dev = X_contract.iloc[development_index].reset_index(drop=True)
    X_dev_age = X_age.iloc[development_index].reset_index(drop=True)

    cv = make_cv()

    rf_search_summary, rf_best_params = run_search(
        "random_forest_contract_23",
        make_pipeline(make_rf({}), "contract_23"),
        RF_PARAM_DISTRIBUTION,
        X_dev,
        y_dev,
        RF_SEARCH_ITERATIONS,
        cv,
    )
    et_search_summary, et_best_params = run_search(
        "extra_trees_contract_23",
        make_pipeline(ExtraTreesClassifier(random_state=42, n_jobs=1), "contract_23"),
        EXTRA_TREES_PARAM_DISTRIBUTION,
        X_dev,
        y_dev,
        OTHER_SEARCH_ITERATIONS,
        cv,
    )
    hgb_search_summary, hgb_best_params = run_search(
        "hist_gradient_boosting_contract_23",
        make_pipeline(HistGradientBoostingClassifier(random_state=42), "contract_23"),
        HIST_GB_PARAM_DISTRIBUTION,
        X_dev,
        y_dev,
        OTHER_SEARCH_ITERATIONS,
        cv,
    )
    lr_search_summary, lr_best_params = run_search(
        "logistic_regression_contract_23",
        make_pipeline(LogisticRegression(random_state=42), "contract_23"),
        LOGISTIC_PARAM_DISTRIBUTION,
        X_dev,
        y_dev,
        OTHER_SEARCH_ITERATIONS,
        cv,
    )

    search_summary = {
        "created_with": "experiments/rf_v2/search_models.py",
        "development_rows": int(len(y_dev)),
        "holdout_used": False,
        "searches": [
            rf_search_summary,
            et_search_summary,
            hgb_search_summary,
            lr_search_summary,
        ],
        "environment": environment_info(),
    }
    write_json(EXPERIMENT_DIR / "search_summary.json", search_summary)

    et_params = dict(et_best_params)
    et_params.setdefault("n_jobs", 1)
    hgb_params = dict(hgb_best_params)
    lr_params = dict(lr_best_params)

    candidates: dict[str, tuple[Any, Any]] = {
        "rf_baseline_config": (
            make_pipeline(make_rf(BASELINE_RF_PARAMS), "contract_23"),
            X_dev,
        ),
        "rf_previous_candidate": (
            make_pipeline(make_rf(PREVIOUS_CANDIDATE_PARAMS), "contract_23"),
            X_dev,
        ),
        "rf_tuned_contract_23": (
            make_pipeline(make_rf(rf_best_params), "contract_23"),
            X_dev,
        ),
        "rf_tuned_no_vehicle_category": (
            make_pipeline(make_rf(rf_best_params), "no_vehicle_category"),
            X_dev,
        ),
        "rf_tuned_with_age_experimental": (
            make_pipeline(make_rf(rf_best_params), "with_age"),
            X_dev_age,
        ),
        "extra_trees_tuned": (
            make_pipeline(ExtraTreesClassifier(**et_params), "contract_23"),
            X_dev,
        ),
        "hist_gradient_boosting_tuned": (
            make_pipeline(HistGradientBoostingClassifier(**hgb_params), "contract_23"),
            X_dev,
        ),
        "logistic_regression_tuned": (
            make_pipeline(LogisticRegression(**lr_params), "contract_23"),
            X_dev,
        ),
    }

    comparison: dict[str, Any] = {
        "created_with": "experiments/rf_v2/search_models.py",
        "development_rows": int(len(y_dev)),
        "holdout_used": False,
        "cv": "RepeatedStratifiedKFold(5 folds x 3 repeats, random_state=42)",
        "threshold_for_cv_table": 0.5,
        "candidates": {},
        "environment": environment_info(),
    }
    npz_payload: dict[str, np.ndarray] = {"y_development": y_dev.to_numpy(dtype=int)}

    for candidate_name, (pipeline, features) in candidates.items():
        print(f"\n--- CV EVALUATION: {candidate_name} ---", flush=True)
        started = time.perf_counter()
        evaluation = evaluate_cv(pipeline, features, y_dev, cv, threshold=0.5)
        elapsed = time.perf_counter() - started
        comparison["candidates"][candidate_name] = {
            "variant": (
                "with_age_experimental"
                if candidate_name == "rf_tuned_with_age_experimental"
                else "no_vehicle_category"
                if candidate_name == "rf_tuned_no_vehicle_category"
                else "contract_23"
            ),
            "eligible_for_deployment": candidate_name != "rf_tuned_with_age_experimental",
            "mean_std_at_0.5": evaluation["mean_std"],
            "aggregate_oof_at_0.5": evaluation["aggregate"],
            "fold_metrics_at_0.5": evaluation["fold_metrics"],
            "elapsed_seconds": float(elapsed),
        }
        npz_payload[f"{candidate_name}__oof"] = evaluation["oof_probability"]
        for fold_number, (probability, validation_index) in enumerate(
            zip(evaluation["fold_probabilities"], evaluation["fold_validation_indices"]),
            start=1,
        ):
            npz_payload[f"{candidate_name}__fold_{fold_number:02d}_indices"] = validation_index
            npz_payload[f"{candidate_name}__fold_{fold_number:02d}_proba"] = probability
        print(
            f"  AP={evaluation['mean_std']['pr_auc']['mean']:.4f} "
            f"+/-{evaluation['mean_std']['pr_auc']['std']:.4f} "
            f"ROC={evaluation['mean_std']['roc_auc']['mean']:.4f} "
            f"F1@0.5={evaluation['mean_std']['f1']['mean']:.4f} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    write_json(EXPERIMENT_DIR / "cv_comparison.json", comparison)
    npz_path = EXPERIMENT_DIR / "cv_fold_predictions.npz"
    np.savez_compressed(npz_path, **npz_payload)

    print("\nWrote:", (EXPERIMENT_DIR / "search_summary.json").relative_to(EXPERIMENT_DIR.parents[2]))
    print("Wrote:", (EXPERIMENT_DIR / "cv_comparison.json").relative_to(EXPERIMENT_DIR.parents[2]))
    print("Wrote:", npz_path.relative_to(EXPERIMENT_DIR.parents[2]))
    print("\nCV AP ranking (deployment-eligible only):", flush=True)
    ranked = []
    for name, info in comparison["candidates"].items():
        if info["eligible_for_deployment"]:
            ranked.append((info["mean_std_at_0.5"]["pr_auc"]["mean"], name))
    for score, name in sorted(ranked, reverse=True):
        print(f"  {name}: {score:.4f}")


if __name__ == "__main__":
    main()
