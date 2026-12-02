from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

KEEP_WORDS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "without"}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - KEEP_WORDS)

def make_model(alpha: float = 0.5, ngram_range: tuple = (1, 2)) -> Pipeline:

    return make_pipeline(
        TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_df=0.9,
                        sublinear_tf=True, stop_words=STOP_WORDS),
        MultinomialNB(alpha=alpha),
    )

def tune_model(X_train, y_train, cv: int = 5):

    grid = GridSearchCV(
        make_model(),
        {"multinomialnb__alpha": [0.1, 0.3, 0.5, 1.0],
         "tfidfvectorizer__ngram_range": [(1, 1), (1, 2)]},
        scoring="average_precision", cv=cv, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, float(grid.best_score_)

def oof_proba(X, y, alpha: float, ngram_range: tuple, n_splits: int = 5, seed: int = 42) -> np.ndarray:

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(make_model(alpha, ngram_range), X, y, cv=skf,
                             method="predict_proba")[:, 1]

THRESHOLD_POLICIES = ("f1", "max-flag-rate", "recall")

def choose_threshold(y_true, proba, policy: str = "max-flag-rate", *, max_flag_rate: float = 0.25,
                     target_recall: float = 0.80, default: float = 0.50) -> float:
    """Pick a decision threshold from labelled predictions.

    The policy is chosen from out-of-fold training predictions, never from the
    test split. 'f1' maximises fraud F1; 'max-flag-rate' keeps the alert share
    within a triage budget; 'recall' is the legacy minimum-recall rule.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if y.size == 0 or p.size == 0:
        return float(default)

    if policy == "recall":
        _, recall, thresholds = precision_recall_curve(y, p)
        ok = thresholds[recall[:-1] >= target_recall]
        return float(ok.max()) if len(ok) else float(default)

    if policy == "f1":
        precision, recall, thresholds = precision_recall_curve(y, p)
        if not len(thresholds):
            return float(default)
        precision, recall = precision[:-1], recall[:-1]
        denominator = precision + recall
        f1 = np.divide(2 * precision * recall, denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
        return float(thresholds[int(np.argmax(f1))])

    if policy == "max-flag-rate":
        if not 0 < max_flag_rate <= 1:
            raise ValueError("max_flag_rate must be in (0, 1].")
        flags = max(1, int(np.ceil(max_flag_rate * len(p))))
        return float(np.sort(p)[::-1][flags - 1])

    raise ValueError(f"Unknown threshold policy {policy!r}; expected one of {THRESHOLD_POLICIES}")

def word_log_ratio(model: Pipeline):

    vec = model.named_steps["tfidfvectorizer"]
    nb = model.named_steps["multinomialnb"]
    words = np.asarray(vec.get_feature_names_out())
    return words, nb.feature_log_prob_[1] - nb.feature_log_prob_[0]

def top_words(model: Pipeline, n: int = 15):

    words, diff = word_log_ratio(model)
    order = np.argsort(diff)
    fraud = pd.DataFrame({"word": words[order[::-1][:n]], "log_ratio": diff[order[::-1][:n]]})
    legit = pd.DataFrame({"word": words[order[:n]], "log_ratio": diff[order[:n]]})
    return fraud, legit
