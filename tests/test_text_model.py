import json
import random

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.preprocess_text import build_clean_dataset, clean_text, normalize_fraud_label
from src.text_model import predict as predict_module
from src.text_model.naive_bayes import choose_threshold, make_model, oof_proba, top_words

LEGIT = [
    "rear ended at a red light police report filed photos taken at the scene",
    "collision on the highway other driver gave insurance details and a witness was present",
    "parked car hit in the lot security camera footage available police were called",
]
SUSPECT = [
    "accident at night no witnesses i do not remember exactly reported weeks later",
    "someone hit my car while parked i did not see anything no police damage very serious",
    "no witnesses vague memory reported late damage severe",
]
FILLER = ["car", "road", "rain", "street", "truck", "signal", "lane", "driver", "mirror", "bumper"]

def synthetic_frame(n=600, seed=0):
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        fraud = rnd.random() < 0.3
        base = rnd.choice(SUSPECT if (fraud and rnd.random() < 0.85) else LEGIT)
        text = base + " " + " ".join(rnd.choices(FILLER, k=rnd.randint(5, 10)))
        rows.append({"Description": text + f" ref {rnd.randint(1, 99999)}", "FraudLabel": int(fraud)})
    return pd.DataFrame(rows)

@pytest.fixture(scope="module")
def saved_model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("nlp_model")
    df = synthetic_frame()
    df["text"] = df["Description"].apply(clean_text)
    model = make_model(alpha=0.5, ngram_range=(1, 2)).fit(df["text"], df["FraudLabel"])
    model_path, meta_path = folder / "nb.joblib", folder / "meta.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    return model_path, meta_path

def test_clean_removes_urls_emails_html():
    out = clean_text("See http://x.com/a or mail me@mail.com <b>now</b>")
    assert "http" not in out and "@" not in out and "<" not in out

def test_clean_replaces_numbers():
    assert clean_text("reported 3 weeks later, phone 5551234") == "reported num weeks later phone num"

def test_clean_keeps_negations_and_apostrophes():
    out = clean_text("No witnesses. I don't remember!")
    assert "no" in out.split() and "witnesses" in out.split() and "don't" in out.split()

def test_clean_handles_non_strings():
    assert clean_text(None) == "none"
    assert clean_text(123) == "num"

def test_normalize_mixed_labels():
    s = pd.Series(["Yes", "no", "Fraud", "legitimate", "1", "0"])
    assert normalize_fraud_label(s).tolist() == [1, 0, 1, 0, 1, 0]

def test_normalize_numeric_labels():
    assert normalize_fraud_label(pd.Series([0, 1, 1, 0])).tolist() == [0, 1, 1, 0]

def test_normalize_unknown_label_raises():
    with pytest.raises(ValueError):
        normalize_fraud_label(pd.Series(["maybe", "yes"]))

def test_build_clean_dataset(tmp_path):
    base = synthetic_frame(400, seed=1)
    dup = base.iloc[[0]].copy()
    conflict = base.iloc[[1]].copy()
    conflict["FraudLabel"] = 1 - conflict["FraudLabel"]
    short = pd.DataFrame({"Description": ["too short"], "FraudLabel": [0]})
    train = pd.concat([base.iloc[:300], dup, conflict, short], ignore_index=True)
    test = base.iloc[300:].copy()
    test["FraudLabel"] = test["FraudLabel"].map({1: "Yes", 0: "No"})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)

    out = build_clean_dataset(tmp_path / "train.csv", tmp_path / "test.csv",
                              tmp_path / "out.csv", verbose=False)
    assert set(out["split"]) == {"train", "test"}
    assert out["text"].is_unique
    assert not out["Description"].isin(["too short"]).any()
    assert set(out["FraudLabel"]) <= {0, 1}
    assert (tmp_path / "out.csv").exists()

def test_choose_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr = choose_threshold(y, p, policy="recall", target_recall=0.8)
    recall = ((p >= thr) & (y == 1)).sum() / (y == 1).sum()
    assert recall >= 0.8

def test_choose_threshold_maximises_f1():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    p = np.clip(y * 0.5 + rng.random(800) * 0.5, 0, 1)
    cuts = np.unique(p)
    f1_scores = []
    for cut in cuts:
        pred = p >= cut
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        fn = (~pred & (y == 1)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1_scores.append(2 * precision * recall / max(precision + recall, 1e-12))
    thr = choose_threshold(y, p, policy="f1")
    chosen = f1_scores[int(np.argmin(np.abs(cuts - thr)))]
    assert chosen >= max(f1_scores) - 1e-12

def test_choose_threshold_respects_alert_budget():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    thr = choose_threshold(y, p, policy="max-flag-rate", max_flag_rate=0.1)
    assert (p >= thr).mean() <= 0.1

def test_choose_threshold_rejects_unknown_policy():
    with pytest.raises(ValueError):
        choose_threshold([0, 1], [0.2, 0.8], policy="accuracy")

def test_oof_proba_shape_and_range():
    df = synthetic_frame(300, seed=2)
    df["text"] = df["Description"].apply(clean_text)
    p = oof_proba(df["text"], df["FraudLabel"], alpha=0.5, ngram_range=(1, 2), n_splits=3)
    assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all()

def test_top_words_find_fraud_signals(saved_model):
    model = joblib.load(saved_model[0])
    fraud, legit = top_words(model, 10)
    assert any("witnesses" in w for w in fraud["word"])
    assert any("police" in w or "report" in w or "photos" in w for w in legit["word"])

def test_score_report_is_probability(saved_model):
    p = predict_module.score_report("Accident at night, no witnesses.", *saved_model)
    assert isinstance(p, float) and 0.0 <= p <= 1.0

def test_suspicious_scores_higher_than_normal(saved_model):
    bad = predict_module.score_report("Accident happened at night, no witnesses, I do not remember exactly, reported weeks later.", *saved_model)
    good = predict_module.score_report("Rear ended at a red light, police report filed and photos taken at the scene.", *saved_model)
    assert bad > good

def test_score_reports_batch(saved_model):
    out = predict_module.score_reports(["no witnesses", "police report filed", "photos taken"], *saved_model)
    assert len(out) == 3 and all(0 <= p <= 1 for p in out)

def test_predict_report_keys_and_label(saved_model):
    info = predict_module.predict_report("No witnesses, I do not remember, reported weeks later.", *saved_model)
    assert {"p_text_fraud", "label", "threshold", "fraud_words", "legit_words"} <= set(info)
    assert info["label"] in {"SUSPICIOUS", "OK"}
    assert any("witnesses" in w for w, _ in info["fraud_words"])

def test_empty_text_does_not_crash(saved_model):
    assert 0.0 <= predict_module.score_report("", *saved_model) <= 1.0
    assert predict_module.explain_report("", model_path=saved_model[0], meta_path=saved_model[1]) == {
        "fraud_words": [], "legit_words": []}

def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_module.score_report("text", tmp_path / "nope.joblib", tmp_path / "nope.json")

def test_single_class_file_is_treated_as_unlabeled(tmp_path):
    base = synthetic_frame(400, seed=3)
    base["ClaimID"] = [f"CLM-{i:05d}" for i in range(len(base))]
    base.iloc[:300].to_csv(tmp_path / "train.csv", index=False)
    hidden = base.iloc[300:].copy()
    hidden["FraudLabel"] = 0
    hidden.to_csv(tmp_path / "test.csv", index=False)

    out = build_clean_dataset(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path / "out.csv",
                              tmp_path / "unl.csv", verbose=False)
    assert len(out) <= 300
    assert out["ClaimID"].str.startswith("CLM-").all()
    unl = pd.read_csv(tmp_path / "unl.csv")
    assert len(unl) == 100 and set(unl["source"]) == {"test"}

def test_use_test_labels_overrides_detection(tmp_path):
    base = synthetic_frame(400, seed=4)
    base.iloc[:300].to_csv(tmp_path / "train.csv", index=False)
    hidden = base.iloc[300:].copy()
    hidden["FraudLabel"] = 0
    hidden.to_csv(tmp_path / "test.csv", index=False)
    out = build_clean_dataset(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path / "out.csv",
                              tmp_path / "unl.csv", use_test_labels=True, verbose=False)
    assert len(out) > 300 and not (tmp_path / "unl.csv").exists()
