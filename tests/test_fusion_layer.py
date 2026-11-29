"""Coordination tests for the additive fusion layer.

All messages and model outputs here are tiny synthetic fixtures used to test
agent coordination. They are not project results and produce no metrics.
"""
from src.integration import prediction_pipeline
from src.integration.agents import AgentMessage, ImageAgent, TabularAgent, TextAgent
from src.integration.blackboard import Blackboard
from src.integration.feature_fusion import FusionAgent


def _message(agent, status="ok", payload=None, confidence=None, explanation=None):
    return AgentMessage(
        agent=agent,
        claim_id="C001",
        status=status,
        payload=payload or {},
        confidence=confidence,
        explanation=explanation or [],
    )


def _normal_messages():
    return {
        "image": _message(
            "image",
            payload={"n_detections": 0, "classes": [], "unexpected_damage_types": []},
        ),
        "text": _message(
            "text", payload={"label": "OK", "threshold": 0.0273}, confidence=0.01
        ),
        "tabular": _message(
            "tabular", payload={"prediction": "Non-Fraud", "threshold": 0.5},
            confidence=0.10,
        ),
    }


def _patch_agents(monkeypatch, messages, calls=None):
    for name, message in messages.items():
        class _FakeAgent:
            def run(self, claim, _message=message, _name=name):
                if calls is not None:
                    calls.append(_name)
                return _message

        monkeypatch.setattr(prediction_pipeline, name.capitalize() + "Agent", _FakeAgent)


def test_all_three_agents_called_once_and_decision_normal(monkeypatch):
    calls = []
    _patch_agents(monkeypatch, _normal_messages(), calls)

    result = prediction_pipeline.analyze_claim(
        prediction_pipeline.ClaimInput(claim_id="C001")
    )

    assert sorted(calls) == ["image", "tabular", "text"]
    assert result["decision"] == "NORMAL"
    assert result["risk_flags"] == []
    assert result["missing"] == []
    assert set(result["evidence"]) == {"image", "text", "tabular"}


def test_review_when_tabular_threshold_reached(monkeypatch):
    messages = _normal_messages()
    messages["tabular"] = _message(
        "tabular", payload={"prediction": "Fraud", "threshold": 0.5}, confidence=0.8
    )
    _patch_agents(monkeypatch, messages)

    result = prediction_pipeline.analyze_claim(
        prediction_pipeline.ClaimInput(claim_id="C001")
    )

    assert result["decision"] == "REVIEW"
    assert "tabular fraud probability reached its threshold" in result["risk_flags"]
    assert result["missing"] == []


def test_insufficient_evidence_when_agent_unavailable(monkeypatch):
    messages = _normal_messages()
    messages["tabular"] = _message(
        "tabular", status="unavailable", explanation=["no tabular features supplied"]
    )
    messages["image"] = _message(
        "image", status="unavailable", explanation=["no image is linked to this claim"]
    )
    _patch_agents(monkeypatch, messages)

    result = prediction_pipeline.analyze_claim(
        prediction_pipeline.ClaimInput(claim_id="C001")
    )

    assert result["decision"] == "INSUFFICIENT_EVIDENCE"
    assert result["missing"] == ["image", "tabular"]
    assert "image unavailable: no image is linked to this claim" in result["reasons"]


def test_image_inconsistency_triggers_review(monkeypatch):
    messages = _normal_messages()
    messages["image"] = _message(
        "image",
        payload={
            "n_detections": 1,
            "classes": ["dent"],
            "unexpected_damage_types": ["dent"],
        },
    )
    _patch_agents(monkeypatch, messages)

    result = prediction_pipeline.analyze_claim(
        prediction_pipeline.ClaimInput(claim_id="C001", reported_damage_types=["scratch"])
    )

    assert result["decision"] == "REVIEW"
    assert "image damage types are inconsistent with the claim" in result["risk_flags"]


def test_image_agent_excludes_crack_from_consistency(monkeypatch):
    def fake_analyze_image(path):
        return {
            "source": "yolo11n",
            "detections": [
                {"damage_type": "crack", "part": None, "confidence": 0.6, "bbox": None}
            ],
        }

    monkeypatch.setattr("src.inference.predict.analyze_image", fake_analyze_image)

    class Claim:
        claim_id = "C001"
        image_path = "car.jpg"
        reported_damage_types = ["dent"]

    message = ImageAgent().run(Claim())

    assert message.status == "ok"
    assert message.payload["unexpected_damage_types"] == []
    assert message.payload["trusted_classes"] == []
    assert any("crack" in line and "excluded" in line for line in message.explanation)


def test_text_agent_reports_missing_description():
    class Claim:
        claim_id = "C001"
        description = None

    message = TextAgent().run(Claim())

    assert message.status == "unavailable"
    assert message.confidence is None
    assert message.explanation == ["no claim description supplied"]


def test_tabular_agent_uses_root_predictor(monkeypatch):
    class FakePredictor:
        @staticmethod
        def predict_fraud(features):
            return {
                "prediction": "Non-Fraud",
                "fraud_probability": 0.12,
                "threshold": 0.5,
            }

    monkeypatch.setattr("src.integration.agents._root_predictor", lambda: FakePredictor)

    class Claim:
        claim_id = "C001"
        tabular_features = {"Month": "Jan"}

    message = TabularAgent().run(Claim())

    assert message.status == "ok"
    assert message.confidence == 0.12
    assert message.payload["prediction"] == "Non-Fraud"


def test_blackboard_tracks_missing_and_returns_copies():
    board = Blackboard("C001")
    message = _message("text")
    board.write(message)

    assert board.has("text") is True
    assert board.has("image") is False
    assert board.missing(["image", "text", "tabular"]) == ["image", "tabular"]

    snapshot = board.messages()
    snapshot["text"].payload["changed"] = True
    assert "changed" not in board.get("text").payload
    assert FusionAgent().decide(board, claim_id="C001")["decision"] == (
        "INSUFFICIENT_EVIDENCE"
    )
