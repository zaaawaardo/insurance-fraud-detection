"""Read-only tests for the finalized evidence-based Agent 4 orchestrator.

No test writes to a dataset, model, CSV or dashboard file. No test runs a
prediction through Agent 4: the RF entry point is patched to fail if invoked.
"""

import ast
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from integration import orchestrator, rf_adapter
from integration.config import CNN_CSV, NLP_CSV, PROJECT_ROOT
from integration.datasets import DatasetUnavailable

FUSION_STATUS = "NOT_APPLICABLE_INDEPENDENT_DATASETS"
INDEPENDENCE_STATEMENT = (
    "The three agents operate on independent datasets. "
    "Their predictions are not linked to the same insurance claim."
)
BANNER = "Independent datasets – No shared Claim ID – No prediction fusion"

FORBIDDEN_KEYS = {
    "combined_score",
    "fusion_score",
    "decision",
    "prediction",
    "vote",
    "majority_vote",
    "global_fraud",
    "global_fraud_score",
}

REQUIRED_PAYLOAD_KEYS = {
    "generated_at_utc",
    "agent",
    "mode",
    "status",
    "fusion_status",
    "banner",
    "dataset_independence_statement",
    "evidence",
    "evidence_report",
    "evidence_summary",
    "agent_availability",
    "artifact_availability",
    "validation_status",
    "missing_prerequisites",
    "gate",
    "preservation",
}

REQUIRED_COMPONENT_KEYS = {
    "agent_name",
    "status",
    "model_name",
    "source_dataset",
    "source",
    "sources",
    "identifier_fields",
    "artifact_availability",
    "validation",
    "prediction_type",
    "evidence",
    "limits",
}


def _all_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


class OrchestratorTests(unittest.TestCase):
    def test_fusion_status_and_mode(self):
        payload = orchestrator.build_status()
        self.assertEqual(payload["agent"], "Agent 4")
        self.assertEqual(payload["mode"], "EVIDENCE_ONLY")
        self.assertEqual(payload["status"], FUSION_STATUS)
        self.assertEqual(payload["fusion_status"], FUSION_STATUS)
        self.assertEqual(payload["gate"]["status"], FUSION_STATUS)
        self.assertFalse(payload["gate"]["fusion_ready"])

    def test_prerequisites_are_explicit_and_unmet(self):
        payload = orchestrator.build_status()
        gate = payload["gate"]
        codes = {item["code"] for item in gate["prerequisites"]}
        self.assertLessEqual(
            {
                "NO_VALIDATED_SHARED_KEY",
                "UNALIGNED_SPLITS",
                "CNN_NO_FRAUD_LABEL",
                "NO_EXECUTABLE_NLP_CNN_ARTIFACTS",
                "NO_CROSS_MODULE_OOF",
            },
            codes,
        )
        self.assertTrue(all(item["met"] is False for item in gate["prerequisites"]))
        self.assertEqual(set(gate["reason_codes"]), codes)
        self.assertEqual(payload["missing_prerequisites"], gate["reason_codes"])
        self.assertTrue(all(item["detail"] for item in gate["prerequisites"]))

    def test_no_global_fraud_score_generated(self):
        payload = orchestrator.build_status()
        keys = set(_all_keys(payload))
        self.assertFalse(FORBIDDEN_KEYS.intersection(keys))
        self.assertFalse(any(key.startswith("global") for key in keys))

    def test_rf_evidence_remains_independent(self):
        rf = orchestrator.build_status()["evidence"]["random_forest"]
        self.assertEqual(rf["identifier_fields"], [])
        self.assertIn("DATA/row/insurance_claims/fraud_oracle.csv", rf["source_dataset"])
        self.assertIn("Fraud / Non-Fraud", rf["prediction_type"])
        self.assertTrue(rf["evidence"]["metadata_only"])
        self.assertIn("pipeline.pkl", " ".join(rf["artifact_availability"]["present"]))

    @unittest.skipUnless(NLP_CSV.is_file(), "local NLP CSV not provisioned")
    def test_nlp_evidence_remains_independent(self):
        nlp = orchestrator.build_status()["evidence"]["nlp"]
        self.assertEqual(nlp["identifier_fields"], ["ClaimID"])
        self.assertIn("text_oof_scores.csv", nlp["source_dataset"])
        self.assertTrue(nlp["evidence"]["fraud_probability"]["available"])
        self.assertEqual(nlp["evidence"]["fraud_probability"]["source_field"], "p_text_fraud")
        self.assertEqual(nlp["evidence"]["fraud_probability"]["calibration"], "NOT_PROVIDED")
        self.assertIsNone(nlp["evidence"]["fraud_probability"]["decision_threshold"])
        self.assertFalse(nlp["evidence"]["fraud_probability"]["individual_rows_displayed"])
        self.assertTrue(nlp["evidence"]["fraud_probability"]["summary"])
        self.assertNotIn("image_id", json.dumps(nlp).lower())

    @unittest.skipUnless(CNN_CSV.is_file(), "local CNN CSV not provisioned")
    def test_cnn_evidence_remains_independent(self):
        cnn = orchestrator.build_status()["evidence"]["cnn"]
        ev = cnn["evidence"]
        self.assertEqual(cnn["identifier_fields"], ["image_id"])
        self.assertIn("cnn_test_predictions.csv", cnn["source_dataset"])
        self.assertTrue(ev["damage_type"]["available"])
        self.assertFalse(ev["damage_severity"]["available"])
        self.assertTrue(ev["confidence_score"]["available"])
        self.assertTrue(ev["confidence_score"]["source_fields"])
        self.assertEqual(ev["fraud_relevance"], "DAMAGE_ANALYSIS_NOT_FRAUD_PREDICTION")

    @unittest.skipUnless(CNN_CSV.is_file(), "local CNN CSV not provisioned")
    def test_cnn_outputs_are_never_fraud_predictions(self):
        cnn = orchestrator.build_status()["evidence"]["cnn"]
        ev = cnn["evidence"]
        self.assertNotIn("fraud_probability", ev)
        self.assertIn("not fraud", ev["source_label"].lower())
        self.assertEqual(ev["damage_severity"]["available"], False)
        blob = json.dumps(ev).lower()
        self.assertNotIn('"prediction": "fraud"', blob)
        self.assertNotIn('"prediction": "non-fraud"', blob)

    def test_no_shared_claim_id_is_fabricated(self):
        payload = orchestrator.build_status()
        gate = payload["gate"]
        self.assertIsNone(gate["shared_key"])
        self.assertIsNone(gate["shared_key_manifest"])
        self.assertFalse(gate["splits_aligned"])
        for value in gate["compatibility"].values():
            self.assertFalse(value)
        self.assertEqual(payload["evidence"]["random_forest"]["identifier_fields"], [])
        cnn_blob = json.dumps(payload["evidence"]["cnn"])
        self.assertIsNone(re.search(r"CLM-\d+", cnn_blob))
        self.assertFalse(
            any(str(key).lower() == "claimid" for key in _all_keys(payload["evidence"]["cnn"]))
        )

    def test_missing_artifacts_are_handled_safely(self):
        with patch(
            "integration.orchestrator.load_nlp",
            side_effect=DatasetUnavailable("missing local CSV"),
        ):
            payload = orchestrator.build_status()
        nlp = payload["evidence"]["nlp"]
        self.assertEqual(nlp["status"], "DATA NOT AVAILABLE")
        self.assertIn("text_oof_scores.csv", json.dumps(nlp))
        self.assertTrue(nlp["artifact_availability"]["missing"])
        self.assertIn("nlp", payload["evidence_summary"]["unavailable_agents"])
        self.assertEqual(payload["evidence"]["random_forest"]["status"], "AVAILABLE")
        self.assertEqual(payload["evidence"]["cnn"]["status"], "AVAILABLE")

    def test_one_unavailable_agent_does_not_crash_orchestrator(self):
        with patch("integration.orchestrator.load_cnn", side_effect=RuntimeError("bad frame")):
            payload = orchestrator.build_status()
        self.assertEqual(payload["evidence"]["cnn"]["status"], "ERROR")
        self.assertIn("cnn", payload["agent_availability"])
        self.assertEqual(payload["fusion_status"], FUSION_STATUS)
        self.assertTrue(payload["evidence_report"]["sections"])

        with patch.object(
            orchestrator.rf_adapter,
            "rf_metadata",
            side_effect=RuntimeError("metadata unavailable"),
        ):
            rf_payload = orchestrator.build_status()
        self.assertEqual(rf_payload["evidence"]["random_forest"]["status"], "ERROR")
        self.assertEqual(rf_payload["evidence"]["nlp"]["status"], "AVAILABLE")

    def test_evidence_report_explains_dataset_independence(self):
        payload = orchestrator.build_status()
        report = payload["evidence_report"]
        self.assertEqual(payload["dataset_independence_statement"], INDEPENDENCE_STATEMENT)
        self.assertEqual(report["dataset_independence_statement"], INDEPENDENCE_STATEMENT)
        self.assertEqual(payload["evidence_summary"]["dataset_independence_statement"], INDEPENDENCE_STATEMENT)
        self.assertEqual(payload["banner"], BANNER)
        self.assertEqual(report["dashboard_banner"], BANNER)
        self.assertEqual(report["sections"], payload["evidence"])
        self.assertEqual(set(report["sections"]), {"random_forest", "nlp", "cnn"})

    def test_api_returns_expected_structured_response(self):
        payload = orchestrator.build_status()
        self.assertTrue(REQUIRED_PAYLOAD_KEYS.issubset(set(payload)))
        for name in ("random_forest", "nlp", "cnn"):
            self.assertTrue(
                REQUIRED_COMPONENT_KEYS.issubset(set(payload["evidence"][name])),
                name,
            )
        self.assertEqual(payload["agent_availability"], payload["gate"]["module_availability"])
        self.assertEqual(set(payload["artifact_availability"]), {"random_forest", "nlp", "cnn"})
        self.assertEqual(set(payload["validation_status"]), {"random_forest", "nlp", "cnn"})
        self.assertEqual(payload["missing_prerequisites"], payload["gate"]["reason_codes"])

    def test_never_runs_the_rf_model(self):
        module = rf_adapter._predict_module()
        with patch.object(
            module,
            "predict_fraud",
            side_effect=AssertionError("Agent 4 must not run the RF model"),
        ):
            payload = orchestrator.build_status()
        self.assertEqual(payload["status"], FUSION_STATUS)

    def test_source_has_no_model_call_or_holdout_reference(self):
        source = (PROJECT_ROOT / "integration" / "orchestrator.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "predict_fraud"
        ]
        self.assertFalse(calls)
        self.assertNotIn("holdout", source.lower())

    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_existing_validators_are_reused(self):
        evidence = orchestrator.build_status()["evidence"]
        nlp_validation = evidence["nlp"]["validation"]
        cnn_validation = evidence["cnn"]["validation"]
        self.assertTrue(nlp_validation["ok"], nlp_validation["errors"])
        self.assertTrue(cnn_validation["ok"], cnn_validation["errors"])
        self.assertEqual(nlp_validation["source"], "text_oof_scores.csv")
        self.assertEqual(cnn_validation["source"], "cnn_test_predictions.csv")
        self.assertGreater(evidence["nlp"]["evidence"]["row_count"], 0)
        self.assertGreater(evidence["cnn"]["evidence"]["row_count"], 0)

    def test_dashboard_and_route_contract(self):
        static_dir = PROJECT_ROOT / "integration" / "static"
        index = (static_dir / "index.html").read_text(encoding="utf-8")
        app = (static_dir / "app.js").read_text(encoding="utf-8")
        server = (PROJECT_ROOT / "integration" / "server.py").read_text(encoding="utf-8")

        self.assertIn('id="orchestrator-status"', index)
        self.assertIn("Agent 4 — Evidence Report", index)
        self.assertNotIn(BANNER, index)
        self.assertNotIn(INDEPENDENCE_STATEMENT, index)
        self.assertEqual(index.count('role="tablist"'), 1)
        self.assertEqual(index.count('role="tab"'), 5)

        self.assertIn("/api/orchestrator/status", app)
        self.assertIn("loadOrchestrator()", app)
        self.assertIn('["Orchestrator", () => loadOrchestrator()]', app)
        self.assertNotIn(BANNER, app)
        self.assertNotIn(INDEPENDENCE_STATEMENT, app)
        self.assertNotIn("setBanner(summary.notice)", app)
        self.assertIn("Unified evidence view", app)
        self.assertIn("Specialist evidence", app)
        self.assertIn("Evidence Summary", app)
        for label in (
            "Model name",
            "Prediction type",
            "Source dataset",
            "Fraud probability",
            "Damage Type",
            "Damage Severity",
            "Confidence Score",
            "Damage Analysis – Not Fraud Prediction",
            "Available agents",
            "Unavailable agents",
            "Missing artifacts",
            "Validation limitations",
        ):
            self.assertIn(label, app, label)
        self.assertNotIn("/api/orchestrator/decision", app)

        self.assertIn('path == "/api/orchestrator/status"', server)


if __name__ == "__main__":
    unittest.main()
