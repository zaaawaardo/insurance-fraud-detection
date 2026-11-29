"""Rule-based fusion of the three agent messages.

There is no labelled dataset that links vehicle photos to claims, so no fused
model was trained and no fused accuracy is claimed. This policy combines the
existing model thresholds and a damage-consistency flag, and always reports
which evidence was missing.
"""
from __future__ import annotations

from typing import Any

from src.integration.agents import AgentMessage
from src.integration.blackboard import Blackboard

EXPECTED_AGENTS = ("image", "text", "tabular")


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def collect_features(board: Blackboard) -> dict:
    """Flatten available messages into a JSON-friendly evidence record.

    Only values actually returned by agents are included; missing values stay
    absent rather than being filled with zeros or guesses.
    """
    features: dict[str, Any] = {}
    tabular = board.get("tabular")
    text = board.get("text")
    image = board.get("image")

    if tabular is not None and tabular.status == "ok":
        features["p_tabular_fraud"] = tabular.confidence
        features["tabular_prediction"] = tabular.payload.get("prediction")
        features["tabular_threshold"] = _as_float(tabular.payload.get("threshold"))
    if text is not None and text.status == "ok":
        features["p_text_fraud"] = text.confidence
        features["text_label"] = text.payload.get("label")
        features["text_threshold"] = _as_float(text.payload.get("threshold"))
    if image is not None and image.status == "ok":
        features["image_source"] = image.payload.get("source")
        features["image_n_detections"] = image.payload.get("n_detections")
        features["image_classes"] = image.payload.get("classes")
        features["image_unexpected_damage_types"] = image.payload.get(
            "unexpected_damage_types"
        )

    features["available_agents"] = [a for a in EXPECTED_AGENTS if board.has(a)]
    return features


def _evidence(message: AgentMessage | None) -> dict:
    if message is None:
        return {"status": "not_run"}
    return {
        "status": message.status,
        "confidence": message.confidence,
        "explanation": list(message.explanation),
        "payload": dict(message.payload),
    }


class FusionAgent:
    """Combine agent messages into a decision with a human-readable reason list."""

    name = "fusion"

    def decide(self, board: Blackboard, claim_id: str | None = None) -> dict:
        reasons: list[str] = []
        risk_flags: list[str] = []

        tabular = board.get("tabular")
        text = board.get("text")
        image = board.get("image")
        missing = board.missing(EXPECTED_AGENTS)

        # Tabular agent drives the baseline decision using its own saved threshold.
        if tabular is not None and tabular.status == "ok":
            p_tab = tabular.confidence
            threshold = _as_float(tabular.payload.get("threshold"))
            reasons.append(
                "tabular: prediction={!r}, probability={}, threshold={}".format(
                    tabular.payload.get("prediction"), p_tab, threshold
                )
            )
            if p_tab is not None and threshold is not None and p_tab >= threshold:
                risk_flags.append("tabular fraud probability reached its threshold")
        else:
            detail = tabular.explanation[0] if tabular is not None else "tabular agent not run"
            reasons.append("tabular unavailable: " + detail)

        # Text is independent: the frozen RF contract has 23 tabular features and
        # no text feature, so this does not double-count the text signal.
        if text is not None and text.status == "ok":
            p_text = text.confidence
            threshold = _as_float(text.payload.get("threshold"))
            reasons.append(
                "text: label={!r}, probability={}, threshold={}".format(
                    text.payload.get("label"), p_text, threshold
                )
            )
            if p_text is not None and threshold is not None and p_text >= threshold:
                risk_flags.append("text score reached its suspicious threshold")
        else:
            detail = text.explanation[0] if text is not None else "text agent not run"
            reasons.append("text unavailable: " + detail)

        if image is not None and image.status == "ok":
            unexpected = image.payload.get("unexpected_damage_types") or []
            reasons.append(
                "image: {} detection(s), unexpected damage types={}".format(
                    image.payload.get("n_detections"), unexpected
                )
            )
            if unexpected:
                risk_flags.append("image damage types are inconsistent with the claim")
        else:
            detail = image.explanation[0] if image is not None else "image agent not run"
            reasons.append("image unavailable: " + detail)

        if risk_flags:
            decision = "REVIEW"
        elif missing:
            decision = "INSUFFICIENT_EVIDENCE"
        else:
            decision = "NORMAL"

        reasons.extend(risk_flags)
        if missing:
            reasons.append("missing evidence: " + ", ".join(missing))

        return {
            "claim_id": claim_id,
            "decision": decision,
            "reasons": reasons,
            "missing": missing,
            "risk_flags": risk_flags,
            "evidence": {
                "image": _evidence(image),
                "text": _evidence(text),
                "tabular": _evidence(tabular),
            },
            "features": collect_features(board),
            "policy": "rule-based fusion; no fused model trained, performance not measured",
        }
