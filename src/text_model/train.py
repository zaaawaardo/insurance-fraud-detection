from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from src.text_model.dataset import (FIGURES_DIR, MODEL_DIR, OOF_PATH, PROCESSED_PATH, RESULTS_DIR,
                                    UNLABELED_PATH, UNLABELED_SCORES_PATH, load_processed, split_xy)
from src.text_model.evaluate import compute_metrics, save_nb_figures
from src.text_model.naive_bayes import choose_threshold, make_model, oof_proba, tune_model

def train_naive_bayes(
    processed_path: Path = PROCESSED_PATH,
    model_dir: Path = MODEL_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    oof_path: Path = OOF_PATH,
    unlabeled_path: Path = UNLABELED_PATH,
    unlabeled_scores_path: Path = UNLABELED_SCORES_PATH,
    target_recall: float = 0.80,
    make_figures: bool = True,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    df = load_processed(processed_path)
    X_train, y_train, X_test, y_test = split_xy(df, "text")
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | fraud rate {y_train.mean():.2%}")

    model, params, cv_score = tune_model(X_train, y_train)
    alpha = params["multinomialnb__alpha"]
    ngram = params["tfidfvectorizer__ngram_range"]
    print(f"Best params: alpha={alpha}, ngram_range={ngram} (CV PR-AUC {cv_score:.4f})")

    oof_train = oof_proba(X_train, y_train, alpha, ngram, seed=seed)
    threshold = choose_threshold(y_train, oof_train, target_recall)
    print(f"Threshold: {threshold:.3f}")

    proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, proba, threshold)
    print("Test metrics:", json.dumps(metrics, indent=2))

    if make_figures:
        paths = save_nb_figures(model, df, y_test, proba, threshold, figures_dir)
        print(f"Saved {len(paths)} figures to {figures_dir}")

    oof_all = oof_proba(df["text"], df["FraudLabel"], alpha, ngram, seed=seed)
    scores = df[["row_id", "ClaimID", "Description", "FraudLabel", "split"]].copy()
    scores["p_text_fraud"] = oof_all
    Path(oof_path).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(oof_path, index=False)

    final_model = make_model(alpha, ngram).fit(df["text"], df["FraudLabel"])
    model_dir, results_dir = Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_dir / "nb_text.joblib")

    seconds = round(time.time() - t0, 1)
    metadata = {
        "model": "TfidfVectorizer + MultinomialNB",
        "alpha": alpha,
        "ngram_range": list(ngram),
        "threshold": threshold,
        "target_recall_on_train_oof": target_recall,
        "cv_pr_auc": round(cv_score, 4),
        "trained_on_rows": int(len(df)),
        "train_seconds": seconds,
        "test_metrics": metrics,
        "preprocessing": "clean_text",
    }
    (model_dir / "nb_text_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (results_dir / "nb_metrics.json").write_text(
        json.dumps({"model": "Naive Bayes", "train_seconds": seconds, **metrics}, indent=2), encoding="utf-8")
    pd.DataFrame({"row_id": df.loc[X_test.index, "row_id"].values,
                  "ClaimID": df.loc[X_test.index, "ClaimID"].values,
                  "y_true": y_test.values, "p_fraud": proba}).to_csv(
        results_dir / "nb_test_predictions.csv", index=False)

    if Path(unlabeled_path).exists():
        unl = pd.read_csv(unlabeled_path)
        unl["p_text_fraud"] = final_model.predict_proba(unl["text"])[:, 1]
        unl[["ClaimID", "source", "p_text_fraud"]].to_csv(unlabeled_scores_path, index=False)
        print(f"Scored {len(unl)} unlabeled claims -> {unlabeled_scores_path}")

    print(f"Saved model to {model_dir / 'nb_text.joblib'} in {seconds}s")
    return metadata

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Naive Bayes text model.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    train_naive_bayes(args.data, target_recall=args.target_recall, make_figures=not args.no_figures)

if __name__ == "__main__":
    main()
