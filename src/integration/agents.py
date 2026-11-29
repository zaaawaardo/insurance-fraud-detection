"""Agent wrappers for the three real model interfaces.

This is an additive fusion layer. It does not modify Ikram's top-level
``integration/`` evidence dashboard, the text model, the image model, or the
root ``predict.py``. Each agent calls one existing public function and returns a
uniform ``AgentMessage``. Missing inputs or unavailable artefacts produce an
explicit ``unavailable`` message, never an invented prediction.

Crack is recorded but excluded from fraud evidence because it is rare and weak.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

# Damage classes allowed in a consistency rule. Crack is deliberately excluded.
SAFE_DAMAGE_CLASSES = ("dent", "scratch", "glass shatter", "tire flat")


@dataclass
class AgentMessage:
    """One agent's contribution to a claim decision."""

    agent: str
    claim_id: str | None = None
    payload: dict = field(default_factory=dict)
    confidence: float | None = None
    status: str = "ok"  # "ok" or "unavailable"
    explanation: list[str] = field(default_factory=list)


class BaseAgent:
    name = "base"

    def run(self, claim: Any) -> AgentMessage:
        raise NotImplementedError


class ImageAgent(BaseAgent):
    name = "image"

    def run(self, claim: Any) -> AgentMessage:
        image_path = getattr(claim, "image_path", None)
        claim_id = getattr(claim, "claim_id", None)
        if not image_path:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=["no image is linked to this claim"],
            )

        try:
            from src.inference.predict import analyze_image

            result = analyze_image(image_path)
        except Exception as exc:  # missing weights, bad file, import error, ...
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=[f"image inference unavailable: {type(exc).__name__}: {exc}"],
            )

        damages = [
            {
                "damage_type": d.get("damage_type"),
                "part": d.get("part"),
                "confidence": d.get("confidence"),
                "bbox": d.get("bbox"),
            }
            for d in result.get("detections", [])
        ]
        classes = sorted({d["damage_type"] for d in damages if d["damage_type"]})
        trusted = [c for c in classes if c in SAFE_DAMAGE_CLASSES]
        reported = list(getattr(claim, "reported_damage_types", None) or [])
        unexpected = sorted(set(trusted) - set(reported)) if reported else []

        explanation = [
            f"{result.get('source', 'unknown')} produced {len(damages)} detection(s)"
        ]
        if reported:
            if unexpected:
                explanation.append(
                    "detected damage types not reported in the claim: "
                    + ", ".join(unexpected)
                )
            else:
                explanation.append("detected damage types are consistent with the claim")
        else:
            explanation.append(
                "claim reported no damage types; no consistency check performed"
            )
        if "crack" in classes:
            explanation.append(
                "crack detected but excluded from fraud evidence (rare and weak class)"
            )

        return AgentMessage(
            self.name, claim_id,
            payload={
                "source": result.get("source"),
                "n_detections": len(damages),
                "damages": damages,
                "classes": classes,
                "trusted_classes": trusted,
                "unexpected_damage_types": unexpected,
            },
            explanation=explanation,
        )


class TextAgent(BaseAgent):
    name = "text"

    def run(self, claim: Any) -> AgentMessage:
        description = getattr(claim, "description", None)
        claim_id = getattr(claim, "claim_id", None)
        if not description or not description.strip():
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=["no claim description supplied"],
            )

        try:
            from src.text_model.predict import predict_report

            result = predict_report(description)
        except Exception as exc:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=[f"text scoring unavailable: {type(exc).__name__}: {exc}"],
            )

        try:
            score = float(result["p_text_fraud"])
        except (KeyError, TypeError, ValueError) as exc:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=[f"text model returned no usable score: {exc}"],
            )

        return AgentMessage(
            self.name, claim_id,
            payload={
                "label": result.get("label"),
                "threshold": result.get("threshold"),
                "fraud_words": list(result.get("fraud_words") or [])[:5],
                "legit_words": list(result.get("legit_words") or [])[:5],
            },
            confidence=score,
            explanation=[f"text model returned label={result.get('label')!r}"],
        )


_ROOT_PREDICTOR: Any = None


def _root_predictor() -> Any:
    """Load the root ``predict.py`` (Ikram's public interface) lazily.

    The module loads its three artefacts at import time. A fresh clone without
    the Git LFS object for ``pipeline.pkl`` raises here and is reported as
    ``unavailable`` by ``TabularAgent``.
    """
    global _ROOT_PREDICTOR
    if _ROOT_PREDICTOR is None:
        path = ROOT / "predict.py"
        spec = importlib.util.spec_from_file_location("project_root_predict", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ROOT_PREDICTOR = module
    return _ROOT_PREDICTOR


class TabularAgent(BaseAgent):
    name = "tabular"

    def run(self, claim: Any) -> AgentMessage:
        features = getattr(claim, "tabular_features", None)
        claim_id = getattr(claim, "claim_id", None)
        if not features:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=["no tabular features supplied"],
            )

        try:
            result = _root_predictor().predict_fraud(features)
        except Exception as exc:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=[f"tabular prediction unavailable: {type(exc).__name__}: {exc}"],
            )

        try:
            probability = float(result["fraud_probability"])
        except (KeyError, TypeError, ValueError) as exc:
            return AgentMessage(
                self.name, claim_id, status="unavailable",
                explanation=[f"tabular model returned no usable probability: {exc}"],
            )

        return AgentMessage(
            self.name, claim_id,
            payload={
                "prediction": result.get("prediction"),
                "threshold": result.get("threshold"),
            },
            confidence=probability,
            explanation=[f"tabular model returned {result.get('prediction')!r}"],
        )
