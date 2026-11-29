"""Agent 4: evidence-based coordination of three independent agents.

This module builds a unified Evidence Report without unifying the underlying
predictions. RF, NLP and CNN results are kept in separate sections, each with
its own source, format, validation state and limitations. The orchestrator does
not run a model, does not infer a shared record key and does not produce a
global fraud decision.
"""

from datetime import datetime, timezone

from . import preservation, rf_adapter
from .config import CNN_CSV, INDEPENDENCE_NOTICE, NLP_CSV, PROJECT_ROOT
from .datasets import DatasetUnavailable, load_cnn, load_nlp

FUSION_MODE = "EVIDENCE_ONLY"
FUSION_STATUS = "NOT_APPLICABLE_INDEPENDENT_DATASETS"

DATASET_INDEPENDENCE_STATEMENT = (
    "The three agents operate on independent datasets. "
    "Their predictions are not linked to the same insurance claim."
)
DASHBOARD_BANNER = "Independent datasets – No shared Claim ID – No prediction fusion"

_AGENT_NAMES = {
    "random_forest": "Random Forest Agent",
    "nlp": "NLP Agent",
    "cnn": "CNN Agent",
}

# Prerequisites remain absent. They describe why fusion is not applicable, not
# work to be performed implicitly by this orchestrator.
_PREREQUISITES = (
    (
        "NO_VALIDATED_SHARED_KEY",
        "No validated key links RF rows, NLP ClaimID values and CNN image_id values; none is inferred here.",
    ),
    (
        "UNALIGNED_SPLITS",
        "NLP discloses train/test splits, CNN is a test-only file and RF uses its own internal split; no common split manifest exists.",
    ),
    (
        "CNN_NO_FRAUD_LABEL",
        "CNN outputs damage types and scores, not a fraud label or fraud probability.",
    ),
    (
        "NO_EXECUTABLE_NLP_CNN_ARTIFACTS",
        "No saved NLP or CNN model artifact is available; only original result CSVs are loaded.",
    ),
    (
        "NO_CROSS_MODULE_OOF",
        "No aligned out-of-fold fraud scores cover all three modules, so no meta-model can be fitted or validated.",
    ),
)

_WHY_NO_UNIFIED_DECISION = (
    "The three datasets are independent and no validated shared claim key exists.",
    "NLP scores have no supplied calibration or decision threshold.",
    "CNN scores describe damage types and cannot be interpreted as fraud evidence.",
    "Splits, targets and artifacts are not aligned across the three agents.",
)


def _relative(path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _artifact_state(paths, missing_labels=()) -> dict:
    present = []
    missing = []
    for path in paths:
        resolved = PROJECT_ROOT / path
        (present if resolved.is_file() else missing).append(path)
    missing.extend(missing_labels)
    return {"present": present, "missing": missing}


def _unavailable_component(
    module: str,
    source: str,
    error: str,
    limits: list[str],
    status: str = "DATA NOT AVAILABLE",
) -> dict:
    """Return a complete, isolated component when a source cannot be read."""

    return {
        "module": module,
        "agent_name": _AGENT_NAMES[module],
        "status": status,
        "model_name": "NOT_AVAILABLE_IN_ARTIFACTS",
        "source_dataset": source,
        "source": source,
        "sources": [source],
        "identifier_fields": [],
        "artifact_availability": {"present": [], "missing": [source]},
        "validation": {
            "ok": False,
            "source": source,
            "errors": [error],
            "warnings": [],
        },
        "prediction_type": "NOT_AVAILABLE",
        "evidence": {"error": error},
        "limits": [f"Unavailable: {error}"] + list(limits),
    }


def _rf_component() -> dict:
    """Read RF metadata only; the frozen model is never executed here."""

    sources = [
        "predict.py",
        "models/candidates/random_forest_v2/pipeline.pkl",
        "models/candidates/random_forest_v2/threshold.pkl",
    ]
    dataset = "DATA/row/insurance_claims/fraud_oracle.csv"
    limits = [
        "Metadata only: Agent 4 does not run a Random Forest prediction.",
        "No claim identifier is exposed with an RF result.",
        "The frozen RF threshold belongs to RF alone and is not reused by other modules.",
    ]
    try:
        metadata = rf_adapter.rf_metadata()
    except Exception as exc:
        return _unavailable_component("random_forest", sources[0], str(exc), limits, status="ERROR")

    actual_sources = list(metadata.get("source_files", sources))
    count = metadata.get("expected_feature_count")
    return {
        "module": "random_forest",
        "agent_name": _AGENT_NAMES["random_forest"],
        "status": metadata.get("status", "AVAILABLE"),
        "model_name": metadata.get("winner") or "NOT_RECORDED_IN_ARTIFACT",
        "source_dataset": dataset,
        "source": "predict.py -> frozen rf_tuned_contract_23 pipeline (metadata only)",
        "sources": actual_sources,
        "identifier_fields": [],
        "artifact_availability": _artifact_state(actual_sources),
        "validation": {
            "ok": True,
            "source": "predict.py -> frozen pipeline metadata",
            "verified_columns": count,
            "expected_columns": count,
            "errors": [],
            "warnings": [],
        },
        "prediction_type": "Fraud / Non-Fraud on tabular data (independent RF output)",
        "evidence": {
            "winner": metadata.get("winner"),
            "feature_contract": metadata.get("feature_contract"),
            "expected_feature_count": count,
            "threshold": metadata.get("threshold"),
            "note": metadata.get("note"),
            "metadata_only": True,
        },
        "limits": limits,
    }


def _nlp_component() -> dict:
    source = _relative(NLP_CSV)
    limits = [
        "Original CSV scores only: no live NLP model is executed.",
        "p_text_fraud has no supplied decision threshold and is not a calibrated fusion score.",
        "ClaimID belongs to the NLP file and is not a validated key for RF or CNN records.",
        "No individual prediction rows are displayed in the Evidence Report.",
    ]
    missing = [
        "saved NLP model artifact",
        "NLP probability calibration artifact",
        "NLP decision threshold artifact",
    ]
    try:
        snapshot = load_nlp()
    except Exception as exc:
        status = "DATA NOT AVAILABLE" if isinstance(exc, DatasetUnavailable) else "ERROR"
        component = _unavailable_component("nlp", source, str(exc), limits, status=status)
        component["artifact_availability"]["missing"] = missing
        return component

    validation = snapshot.validation.as_dict()
    summary = snapshot.summary or {}
    score_available = bool(validation["ok"])
    score_summary = {
        key: summary.get(key)
        for key in ("score_min", "score_max", "score_mean", "score_median")
        if summary.get(key) is not None
    }
    return {
        "module": "nlp",
        "agent_name": _AGENT_NAMES["nlp"],
        "status": "AVAILABLE" if validation["ok"] else "VALIDATION_ERROR",
        "model_name": "NOT_RECORDED_IN_ARTIFACT",
        "source_dataset": source,
        "source": f"{source} (original rows, unchanged)",
        "sources": [snapshot.path],
        "identifier_fields": ["ClaimID"],
        "artifact_availability": _artifact_state([source], missing),
        "validation": validation,
        "prediction_type": "Text fraud score on independent claim descriptions",
        "evidence": {
            "row_count": len(snapshot.rows),
            "split_counts": summary.get("split_counts", {}),
            "source_field": "p_text_fraud",
            "label_field": "FraudLabel",
            "fraud_probability": {
                "available": score_available,
                "source_field": "p_text_fraud",
                "source": source,
                "calibration": "NOT_PROVIDED",
                "decision_threshold": None,
                "summary": score_summary,
                "individual_rows_displayed": False,
                "note": (
                    "Aggregate of original CSV scores only; not a calibrated "
                    "probability and not a global decision."
                ),
            },
            "result_note": "Text fraud scores copied from the original CSV; no live NLP model is run.",
        },
        "limits": limits,
    }


def _cnn_component() -> dict:
    source = _relative(CNN_CSV)
    limits = [
        "Original CSV results only: no live CNN model is executed.",
        "Damage-type scores are not fraud probabilities.",
        "image_id has no validated relationship to ClaimID or to an RF row.",
        "Only a test-only result file is present; no aligned train split is available.",
        "Damage severity is not present in the supplied artifact and is not inferred.",
    ]
    missing = ["saved CNN model artifact", "damage severity artifact"]
    try:
        snapshot = load_cnn()
    except Exception as exc:
        status = "DATA NOT AVAILABLE" if isinstance(exc, DatasetUnavailable) else "ERROR"
        component = _unavailable_component("cnn", source, str(exc), limits, status=status)
        component["artifact_availability"]["missing"] = missing
        return component

    validation = snapshot.validation.as_dict()
    summary = snapshot.summary or {}
    score_fields = [
        f"{damage}_score"
        for damage in (
            "dent",
            "scratch",
            "crack",
            "glass_shatter",
            "lamp_broken",
            "tire_flat",
        )
    ]
    per_damage = summary.get("per_damage_type", {})
    confidence_summary = {
        damage: {"mean_score": values.get("mean_score")}
        for damage, values in per_damage.items()
        if values.get("mean_score") is not None
    }
    damage_available = bool(validation["ok"])
    return {
        "module": "cnn",
        "agent_name": _AGENT_NAMES["cnn"],
        "status": "AVAILABLE" if validation["ok"] else "VALIDATION_ERROR",
        "model_name": "NOT_RECORDED_IN_ARTIFACT",
        "source_dataset": source,
        "source": f"{source} (original rows, unchanged)",
        "sources": [snapshot.path],
        "identifier_fields": ["image_id"],
        "artifact_availability": _artifact_state([source], missing),
        "validation": validation,
        "prediction_type": "Vehicle damage analysis (not a fraud prediction)",
        "evidence": {
            "row_count": len(snapshot.rows),
            "target_fields": ["true_damage_types", "predicted_damage_types", "exact_match"],
            "score_fields": score_fields,
            "damage_type": {
                "available": damage_available,
                "source_field": "predicted_damage_types",
                "observed_types": sorted(summary.get("predicted_damage_types_distribution", {}).keys()),
            },
            "damage_severity": {
                "available": False,
                "source_field": None,
                "reason": (
                    "No damage severity field exists in cnn_test_predictions.csv "
                    "and no severity artifact is available."
                ),
            },
            "confidence_score": {
                "available": damage_available,
                "source_fields": score_fields,
                "summary": confidence_summary,
                "note": "Damage-classification scores from the original CSV, not fraud probabilities.",
            },
            "fraud_relevance": "DAMAGE_ANALYSIS_NOT_FRAUD_PREDICTION",
            "source_label": "Damage Analysis – Not Fraud Prediction",
            "result_note": "Damage predictions copied from the original CSV; not a fraud verdict.",
        },
        "limits": limits,
    }


def _build_gate(components: dict[str, dict]) -> dict:
    prerequisites = [
        {"code": code, "met": False, "detail": detail} for code, detail in _PREREQUISITES
    ]
    unavailable = [
        name for name, component in components.items()
        if component["status"] not in ("AVAILABLE",)
    ]
    if unavailable:
        prerequisites.append(
            {
                "code": "MODULE_UNAVAILABLE",
                "met": False,
                "detail": "Module not available: " + ", ".join(sorted(unavailable)),
            }
        )

    return {
        "status": FUSION_STATUS,
        "fusion_status": FUSION_STATUS,
        "fusion_ready": False,
        "mode": FUSION_MODE,
        "shared_key": None,
        "shared_key_manifest": None,
        "splits_aligned": False,
        "module_availability": {
            name: component["status"] for name, component in components.items()
        },
        "compatibility": {
            "shared_identifier": False,
            "aligned_splits": False,
            "common_fraud_label": False,
            "cross_module_oof": False,
        },
        "prerequisites": prerequisites,
        "reason_codes": [item["code"] for item in prerequisites],
        "policy": "EVIDENCE_ONLY_NO_UNIFIED_DECISION",
    }


def _build_evidence_summary(components: dict[str, dict]) -> dict:
    return {
        "dataset_independence_statement": DATASET_INDEPENDENCE_STATEMENT,
        "available_agents": [
            name for name, component in components.items()
            if component["status"] == "AVAILABLE"
        ],
        "unavailable_agents": [
            name for name, component in components.items()
            if component["status"] != "AVAILABLE"
        ],
        "missing_artifacts": {
            name: component["artifact_availability"]["missing"]
            for name, component in components.items()
        },
        "validation_limitations": [
            f"{component['agent_name']}: {limit}"
            for component in components.values()
            for limit in component["limits"]
        ],
        "why_unified_fraud_decision_cannot_be_generated": list(_WHY_NO_UNIFIED_DECISION),
    }


def build_status() -> dict:
    """Return the structured Evidence Report payload for the dashboard API."""

    components = {
        "random_forest": _rf_component(),
        "nlp": _nlp_component(),
        "cnn": _cnn_component(),
    }
    gate = _build_gate(components)
    summary = _build_evidence_summary(components)
    preservation_result = preservation.check()

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent": "Agent 4",
        "mode": FUSION_MODE,
        "status": FUSION_STATUS,
        "fusion_status": FUSION_STATUS,
        "notice": INDEPENDENCE_NOTICE + " Agent 4 operates in evidence-only mode.",
        "banner": DASHBOARD_BANNER,
        "dataset_independence_statement": DATASET_INDEPENDENCE_STATEMENT,
        "evidence": components,
        "evidence_report": {
            "title": "Evidence Report",
            "dataset_independence_statement": DATASET_INDEPENDENCE_STATEMENT,
            "dashboard_banner": DASHBOARD_BANNER,
            "sections": components,
            "summary": summary,
        },
        "evidence_summary": summary,
        "agent_availability": gate["module_availability"],
        "artifact_availability": {
            name: component["artifact_availability"] for name, component in components.items()
        },
        "validation_status": {
            name: component["validation"] for name, component in components.items()
        },
        "missing_prerequisites": gate["reason_codes"],
        "gate": gate,
        "preservation": {
            "status": preservation_result["status"],
            "checked": preservation_result["checked"],
            "missing_count": preservation_result["missing_count"],
            "mismatch_count": preservation_result["mismatch_count"],
        },
    }
