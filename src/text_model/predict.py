from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from src.data.preprocess_text import clean_text
from src.text_model.dataset import MODEL_DIR
from src.text_model.naive_bayes import word_log_ratio

DEFAULT_MODEL = MODEL_DIR / "nb_text.joblib"
DEFAULT_META = MODEL_DIR / "nb_text_metadata.json"

@lru_cache(maxsize=4)
def _load(model_path: str, meta_path: str):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"{model_path} not found.")
    model = joblib.load(model_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
    return model, meta

def load_model(model_path: Path | None = None, meta_path: Path | None = None):

    return _load(str(model_path or DEFAULT_MODEL), str(meta_path or DEFAULT_META))

def score_reports(texts: Iterable[str], model_path: Path | None = None,
                  meta_path: Path | None = None) -> list[float]:

    model, _ = load_model(model_path, meta_path)
    cleaned = [clean_text(t) for t in texts]
    return [float(p) for p in model.predict_proba(cleaned)[:, 1]]

def score_report(text: str, model_path: Path | None = None, meta_path: Path | None = None) -> float:

    return score_reports([text], model_path, meta_path)[0]

def explain_report(text: str, n: int = 5, model_path: Path | None = None,
                   meta_path: Path | None = None) -> dict:

    model, _ = load_model(model_path, meta_path)
    vec = model.named_steps["tfidfvectorizer"]
    _, diff = word_log_ratio(model)
    row = vec.transform([clean_text(text)]).tocoo()
    if row.nnz == 0:
        return {"fraud_words": [], "legit_words": []}
    contrib = row.data * diff[row.col]
    names = np.asarray(vec.get_feature_names_out())[row.col]
    order = np.argsort(contrib)
    fraud = [(str(names[i]), round(float(contrib[i]), 3)) for i in order[::-1][:n] if contrib[i] > 0]
    legit = [(str(names[i]), round(float(contrib[i]), 3)) for i in order[:n] if contrib[i] < 0]
    return {"fraud_words": fraud, "legit_words": legit}

def predict_report(text: str, model_path: Path | None = None, meta_path: Path | None = None) -> dict:

    _, meta = load_model(model_path, meta_path)
    threshold = float(meta.get("threshold", 0.5))
    p = score_report(text, model_path, meta_path)
    return {
        "p_text_fraud": p,
        "label": "SUSPICIOUS" if p >= threshold else "OK",
        "threshold": threshold,
        **explain_report(text, model_path=model_path, meta_path=meta_path),
    }

if __name__ == "__main__":
    import sys
    report = " ".join(sys.argv[1:]) or "Accident at night, no witnesses, I do not remember exactly, reported weeks later."
    print(json.dumps(predict_report(report), indent=2))
