"""Classification metrics implemented with NumPy only (no scikit-learn needed).

Used by the CNN baseline (multi-label damage classification) and by any future
multi-label classifier.  Every metric is computed from arrays supplied by the
caller; this module never invents results.
"""
from __future__ import annotations

import numpy as np


def _as_2d(y) -> np.ndarray:
    a = np.asarray(y, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a


def binary_confusion(y_true, y_pred) -> dict[str, int]:
    yt, yp = np.asarray(y_true).astype(int).ravel(), np.asarray(y_pred).astype(int).ravel()
    return {
        "tp": int(np.sum((yt == 1) & (yp == 1))),
        "fp": int(np.sum((yt == 0) & (yp == 1))),
        "tn": int(np.sum((yt == 0) & (yp == 0))),
        "fn": int(np.sum((yt == 1) & (yp == 0))),
        "n": int(yt.size),
    }


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def multilabel_report(y_true, y_pred, classes: list[str]) -> dict:
    """Per-class + macro metrics for multi-label predictions already thresholded."""
    yt, yp = _as_2d(y_true), _as_2d(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.shape[1] != len(classes):
        raise ValueError(f"Expected {len(classes)} columns, got {yt.shape[1]}")
    per_class = {}
    for i, name in enumerate(classes):
        cm = binary_confusion(yt[:, i], yp[:, i])
        p, r, f1 = precision_recall_f1(cm["tp"], cm["fp"], cm["fn"])
        per_class[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                           "support": int(np.sum(yt[:, i] == 1)), **cm}
    f1s = [v["f1"] for v in per_class.values()]
    return {
        "classes": per_class,
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "exact_match_accuracy": round(float(np.mean(np.all(yt == yp, axis=1))), 4) if yt.size else 0.0,
        "n_samples": int(yt.shape[0]),
    }


def best_threshold(y_true, y_score, classes: list[str], thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)) -> tuple[float, dict]:
    """Choose the global probability threshold with the best macro-F1 on validation data."""
    best_t, best = 0.5, None
    for t in thresholds:
        report = multilabel_report(y_true, (np.asarray(y_score) >= t).astype(int), classes)
        if best is None or report["macro_f1"] > best["macro_f1"]:
            best_t, best = float(t), report
    return best_t, best
