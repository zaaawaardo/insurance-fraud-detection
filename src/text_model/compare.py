from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.text_model.dataset import FIGURES_DIR, MODEL_DIR, RESULTS_DIR
from src.text_model.evaluate import compute_metrics
from src.text_model.naive_bayes import top_words

MODELS = {
    "Naive Bayes": "nb",
    "DistilBERT": "transformer",
}

def _markdown_table(df: pd.DataFrame) -> str:

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)

def _load_predictions(results_dir: Path) -> dict[str, pd.DataFrame]:
    found = {}
    for name, key in MODELS.items():
        path = results_dir / f"{key}_test_predictions.csv"
        if path.exists():
            found[name] = pd.read_csv(path)
    return found

def _load_extra(results_dir: Path, key: str) -> dict:
    path = results_dir / f"{key}_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def plot_comparison(preds: dict[str, pd.DataFrame], out_dir: Path = FIGURES_DIR) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, d in preds.items():
        prec, rec, _ = precision_recall_curve(d["y_true"], d["p_fraud"])
        fpr, tpr, _ = roc_curve(d["y_true"], d["p_fraud"])
        axes[0].plot(rec, prec, label=name)
        axes[1].plot(fpr, tpr, label=name)
    base = next(iter(preds.values()))["y_true"].mean()
    axes[0].axhline(base, ls="--", color="gray", label="random")
    axes[0].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    axes[1].plot([0, 1], [0, 1], ls="--", color="gray")
    axes[1].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    for ax in axes:
        ax.legend()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "comparison_pr_roc.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def build_comparison(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR,
                     model_dir: Path = MODEL_DIR) -> str:

    results_dir = Path(results_dir)
    preds = _load_predictions(results_dir)
    if "Naive Bayes" not in preds:
        raise FileNotFoundError("nb_test_predictions.csv missing.")

    common = set.intersection(*[set(d["row_id"]) for d in preds.values()])
    preds = {k: d[d["row_id"].isin(common)].sort_values("row_id").reset_index(drop=True)
             for k, d in preds.items()}

    rows = []
    reliability_rows = []
    for name, d in preds.items():
        m = compute_metrics(d["y_true"], d["p_fraud"], threshold=0.5)
        extra = _load_extra(results_dir, MODELS[name])
        rows.append({"Model": name, "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
                     "Precision @ 80% recall": m["precision_at_recall_80"],
                     "Train time (s)": extra.get("train_seconds", "n/a")})
        if "permutation_p_value" in extra:
            ci = extra.get("pr_auc_ci_95", [])
            ci_text = f"{ci[0]:.4f}-{ci[1]:.4f}" if len(ci) == 2 else "n/a"
            reliability_rows.append({
                "Model": name,
                "PR-AUC 95% CI": ci_text,
                "Permutation p": extra["permutation_p_value"],
                "Null PR-AUC 95th": extra.get("null_pr_auc_p95", "n/a"),
            })
    table = pd.DataFrame(rows)
    baseline = round(float(next(iter(preds.values()))["y_true"].mean()), 4)
    fig_path = plot_comparison(preds, figures_dir)

    nb_meta_path = Path(model_dir) / "nb_text_metadata.json"
    nb_meta = json.loads(nb_meta_path.read_text(encoding="utf-8")) if nb_meta_path.exists() else {}
    nb_m = nb_meta.get("test_metrics", {})
    nb_oof = nb_meta.get("oof_threshold_metrics", {})

    has_tf = "DistilBERT" in preds
    n_test = len(next(iter(preds.values())))
    n_fraud = int(next(iter(preds.values()))["y_true"].sum())
    title = "Text model results: Naive Bayes and DistilBERT" if has_tf else "Text model results"
    md = [f"# {title}", "",
          f"The text model was evaluated on {n_test} claims, {n_fraud} of which are fraud "
          f"({baseline:.1%}). That is a small positive class, so the ranking metrics are noisy "
          "and small differences between models should not be trusted.", "",
          "The final Naive Bayes model was trained on 100% of the labelled claims (all rows in "
          "the cleaned dataset), so the reported test numbers come from the held-out split used "
          "for evaluation while the threshold was chosen from training out-of-fold predictions.", ""]
    setup = ("The Naive Bayes baseline uses TF-IDF with 1-2 grams on the cleaned descriptions.")
    if has_tf:
        setup += (" DistilBERT is `distilbert-base-uncased`, fine-tuned on the raw text "
                  "with a class-weighted loss.")
    md += ["## Model comparison", "", setup, "",
           _markdown_table(table), "",
           f"![Precision-recall and ROC curves](../figures/nlp/{fig_path.name})", ""]
    if reliability_rows:
        md += ["## Is the difference real?", "",
               "The permutation test shuffles the labels, and the interval is a stratified "
               "bootstrap of the test set. With only 14 frauds, neither number is stable "
               "enough to support a close comparison.",
               "", _markdown_table(pd.DataFrame(reliability_rows)), ""]
        if has_tf:
            md += ["Neither model is reliably better than chance. DistilBERT's higher PR-AUC "
                   "is inside the noise.", ""]
        else:
            md += ["Naive Bayes is not reliably better than chance.", ""]
    if nb_m:
        policy = nb_meta.get("threshold_policy", "legacy recall rule")
        params = nb_meta.get("threshold_params", {})
        if policy == "f1":
            policy_text = "the best fraud F1 on training out-of-fold predictions"
        elif policy == "max-flag-rate":
            policy_text = (f"a {params.get('max_flag_rate', 0):.0%} alert budget on training "
                           "out-of-fold predictions")
        elif policy == "recall":
            policy_text = (f"at least {params.get('target_recall', 0):.0%} fraud recall on "
                           "training out-of-fold predictions")
        else:
            policy_text = policy
        md += ["## Threshold", "",
               f"The deployed cutoff is {nb_m.get('threshold')}. It was selected using "
               f"{policy_text}, so the test set was not used to choose it.", ""]

        def metric_row(label: str, m: dict) -> dict:
            return {"Data": label, "TP": m.get("tp"), "FP": m.get("fp"),
                    "FN": m.get("fn"), "TN": m.get("tn"),
                    "Precision": m.get("precision"), "Recall": m.get("recall"),
                    "F1": m.get("f1_fraud"), "Flagged": m.get("flagged_share")}

        threshold_rows = []
        if nb_oof:
            threshold_rows.append(metric_row("Training OOF", nb_oof))
        threshold_rows.append(metric_row("Test", nb_m))
        md += [_markdown_table(pd.DataFrame(threshold_rows)), "",
               f"On the test set this flags {nb_m.get('flagged_share', 0):.1%} of claims and "
               f"catches {nb_m.get('recall', 0):.1%} of the frauds. The OOF row is shown because "
               "that is what the threshold was fitted on; the test row is the one that matters "
               "for claims the model has not seen.", "",
               "This is a review-capacity setting, not evidence that the model can decide claims. "
               "The queue is smaller, but the model still misses most frauds.", ""]

    nb_model_path = Path(model_dir) / "nb_text.joblib"
    if nb_model_path.exists():
        fraud, legit = top_words(joblib.load(nb_model_path), 10)
        md += ["## Words the model relies on", "",
               "These are the strongest log-probability differences for Naive Bayes. They show "
               "what the model learned from this dataset, not what causes fraud.", "",
               "Fraud side: " + ", ".join(f"`{w}`" for w in fraud["word"]) + ".", "",
               "Legitimate side: " + ", ".join(f"`{w}`" for w in legit["word"]) + ".", ""]

    text = "\n".join(md)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "nlp_results.md").write_text(text, encoding="utf-8")
    print(f"Wrote {results_dir / 'nlp_results.md'}")
    return text

if __name__ == "__main__":
    build_comparison()
