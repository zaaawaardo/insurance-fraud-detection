"""Present the three module outputs for one claim without merging their datasets.

The text model is trained on CLM-* claim descriptions, the Random Forest on
fraud_oracle.csv, and the image model on CarDD vehicle photos. They share no
claim identifier, so no row-level join or learned fusion is possible. Each
model scores the incoming claim independently and the results are shown side
by side. No combined fraud probability is produced.
"""
from __future__ import annotations

from pathlib import Path

from src.inference.predict import ModelsUnavailableError, analyze_image
from src.text_model.predict import predict_report


def _tabular_score(tabular: dict) -> dict:
    from predict import predict_fraud

    return predict_fraud(tabular)


def assess_claim(description: str, tabular: dict, image_path: str | Path | None = None) -> dict:
    text = predict_report(description)
    tabular_result = _tabular_score(tabular)

    if image_path is None:
        image = {"status": "not_provided"}
    else:
        try:
            result = analyze_image(image_path)
            image = {
                "status": "ok",
                "source": result["source"],
                "n_detections": result["n_detections"],
                "damage_types": sorted({d["damage_type"] for d in result["detections"]}),
                "severity": "unknown",
            }
        except (ModelsUnavailableError, FileNotFoundError, ValueError) as exc:
            image = {"status": "unavailable", "reason": str(exc)}

    return {
        "text": {
            "p_text_fraud": round(text["p_text_fraud"], 4),
            "label": text["label"],
            "threshold": text["threshold"],
        },
        "tabular": {
            "fraud_probability": tabular_result["fraud_probability"],
            "prediction": tabular_result["prediction"],
            "threshold": tabular_result["threshold"],
        },
        "image": image,
        "flags": {
            "text_suspicious": text["label"] == "SUSPICIOUS",
            "tabular_fraud": tabular_result["prediction"] == "Fraud",
            "image_damage_detected": None if image.get("status") != "ok"
                                     else image["n_detections"] > 0,
        },
        "note": "Independent signals from models trained on different datasets; no combined probability.",
    }
