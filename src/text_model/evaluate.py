from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from src.text_model.dataset import FIGURES_DIR
from src.text_model.naive_bayes import top_words

COLORS = {0: "#4C78A8", 1: "#E45756"}
NAMES = {0: "Legitimate", 1: "Fraud"}

def precision_at_recall(y_true, proba, target_recall: float = 0.80) -> float:

    precision, recall, _ = precision_recall_curve(y_true, proba)
    ok = recall >= target_recall
    return float(precision[ok].max()) if ok.any() else float("nan")

def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:

    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "pr_auc_random_baseline": round(float(y.mean()), 4),
        "precision_at_recall_80": round(precision_at_recall(y, p, 0.80), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_fraud": round(f1, 4),
        "flagged_share": round(float(pred.mean()), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_class_balance(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    counts = df["FraudLabel"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([NAMES[i] for i in counts.index], counts.values, color=[COLORS[i] for i in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set(title="Class balance", ylabel="Claims")
    ax.set_ylim(0, counts.max() * 1.2)
    return _save(fig, Path(out_dir) / "class_balance.png")

def plot_text_length(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    lengths = df["text"].str.split().str.len()
    upper = lengths.quantile(0.99)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in (0, 1):
        sel = (df["FraudLabel"] == label) & (lengths <= upper)
        ax.hist(lengths[sel], bins=40, alpha=0.6, color=COLORS[label], label=NAMES[label], density=True)
    ax.set(title="Words per description", xlabel="Words", ylabel="Density")
    ax.legend()
    return _save(fig, Path(out_dir) / "text_length.png")

def plot_top_words(model, out_dir: Path = FIGURES_DIR, n: int = 15) -> Path:
    fraud, legit = top_words(model, n)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(fraud["word"][::-1], fraud["log_ratio"][::-1], color=COLORS[1])
    axes[0].set_title("Words pointing to FRAUD")
    axes[1].barh(legit["word"][::-1], -legit["log_ratio"][::-1], color=COLORS[0])
    axes[1].set_title("Words pointing to LEGITIMATE")
    for ax in axes:
        ax.set_xlabel("log-probability ratio")
    return _save(fig, Path(out_dir) / "nb_top_words.png")

def plot_confusion_matrix(y_true, proba, threshold: float, out_dir: Path = FIGURES_DIR,
                          name: str = "nb") -> Path:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, np.asarray(proba) >= threshold, display_labels=[NAMES[0], NAMES[1]],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{name}: confusion matrix (threshold = {threshold:.2f})")
    return _save(fig, Path(out_dir) / f"{name}_confusion_matrix.png")

def plot_pr_roc(y_true, proba, out_dir: Path = FIGURES_DIR, name: str = "nb") -> Path:
    y = np.asarray(y_true)
    prec, rec, _ = precision_recall_curve(y, proba)
    fpr, tpr, _ = roc_curve(y, proba)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rec, prec, color=COLORS[1])
    axes[0].axhline(y.mean(), ls="--", color="gray", label="random")
    axes[0].set(title=f"{name}: precision-recall (AP = {average_precision_score(y, proba):.3f})",
                xlabel="Recall", ylabel="Precision")
    axes[0].legend()
    axes[1].plot(fpr, tpr, color=COLORS[0])
    axes[1].plot([0, 1], [0, 1], ls="--", color="gray")
    axes[1].set(title=f"{name}: ROC (AUC = {roc_auc_score(y, proba):.3f})",
                xlabel="False positive rate", ylabel="True positive rate")
    return _save(fig, Path(out_dir) / f"{name}_pr_roc.png")

def plot_score_distribution(y_true, proba, threshold: float, out_dir: Path = FIGURES_DIR,
                            name: str = "nb") -> Path:
    y, p = np.asarray(y_true), np.asarray(proba)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in (0, 1):
        ax.hist(p[y == label], bins=30, alpha=0.6, color=COLORS[label], label=NAMES[label], density=True)
    ax.axvline(threshold, color="black", ls="--", label=f"threshold = {threshold:.2f}")
    ax.set(title=f"{name}: p_text_fraud by true class", xlabel="p_text_fraud", ylabel="Density")
    ax.legend()
    return _save(fig, Path(out_dir) / f"{name}_score_distribution.png")

def save_nb_figures(model, df: pd.DataFrame, y_test, proba, threshold: float,
                    out_dir: Path = FIGURES_DIR) -> list[Path]:

    return [
        plot_class_balance(df, out_dir),
        plot_text_length(df, out_dir),
        plot_top_words(model, out_dir),
        plot_confusion_matrix(y_test, proba, threshold, out_dir, "nb"),
        plot_pr_roc(y_test, proba, out_dir, "nb"),
        plot_score_distribution(y_test, proba, threshold, out_dir, "nb"),
    ]
