"""Read-only tests for validation, preservation of rows, and module separation.

Run with: python -m unittest discover -s tests -v
No test writes to any dataset, notebook, model, or prediction CSV.
Tests needing locally provisioned CSVs are skipped when those files are absent.
"""

import json
import unittest

import pandas as pd

from integration import preservation, rf_adapter, service
from integration.config import (
    CNN_COLUMNS,
    CNN_CSV,
    NLP_COLUMNS,
    NLP_CSV,
    PROJECT_ROOT,
    RF_DEFAULT_VALUES,
    TABULAR_CSV,
)
from integration.datasets import load_cnn, load_nlp
from integration.rf_adapter import predict_from_form
from integration.validation import validate_cnn, validate_nlp

LOCAL_DATA_FILES = {
    str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    for path in (NLP_CSV, CNN_CSV, TABULAR_CSV)
}


class ValidationTests(unittest.TestCase):
    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_real_csvs_validate(self):
        self.assertTrue(load_nlp().validation.ok, load_nlp().validation.errors)
        self.assertTrue(load_cnn().validation.ok, load_cnn().validation.errors)

    @unittest.skipUnless(NLP_CSV.is_file(), "local NLP CSV not provisioned")
    def test_nlp_validator_rejects_bad_frames_in_memory(self):
        good = pd.read_csv(NLP_CSV)
        bad_label = good.copy()
        bad_label.loc[0, "FraudLabel"] = 9
        self.assertFalse(validate_nlp(bad_label).ok)

        bad_score = good.copy()
        bad_score.loc[0, "p_text_fraud"] = 1.5
        self.assertFalse(validate_nlp(bad_score).ok)

        missing = good.drop(columns=["ClaimID"])
        self.assertFalse(validate_nlp(missing).ok)

    @unittest.skipUnless(CNN_CSV.is_file(), "local CNN CSV not provisioned")
    def test_cnn_validator_rejects_bad_frames_in_memory(self):
        good = pd.read_csv(CNN_CSV)
        duplicate = good.copy()
        duplicate.loc[1, "image_id"] = duplicate.loc[0, "image_id"]
        self.assertFalse(validate_cnn(duplicate).ok)

        bad_score = good.copy()
        bad_score.loc[0, "dent_score"] = -0.1
        self.assertFalse(validate_cnn(bad_score).ok)


class PreservationTests(unittest.TestCase):
    def test_originals_unchanged(self):
        result = preservation.check()
        self.assertEqual(result["mismatch_count"], 0, result["mismatches"])
        missing = set(result["missing"])
        self.assertLessEqual(missing, LOCAL_DATA_FILES)
        self.assertEqual(result["checked"] + len(missing), 21)
        self.assertEqual(result["checked"], 21 - len(missing))
        if missing:
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "LOCAL DATA MISSING")
        else:
            self.assertTrue(result["ok"])
            self.assertEqual(result["status"], "UNCHANGED")


class SeparationTests(unittest.TestCase):
    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_modules_are_separate_by_columns(self):
        self.assertEqual(tuple(load_nlp().columns), NLP_COLUMNS)
        self.assertEqual(tuple(load_cnn().columns), CNN_COLUMNS)
        self.assertNotIn("image_id", NLP_COLUMNS)
        self.assertNotIn("ClaimID", CNN_COLUMNS)

    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_summary_has_no_join_or_combined_score(self):
        payload = service.build_summary()
        self.assertEqual(set(payload["modules"]), {"random_forest", "nlp", "cnn"})
        self.assertFalse(payload["independence"]["verified_mapping"])
        self.assertFalse(payload["independence"]["record_level_join_performed"])
        self.assertFalse(payload["independence"]["combined_score_present"])

    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_original_rows_are_kept_verbatim(self):
        raw_nlp = pd.read_csv(NLP_CSV)
        raw_cnn = pd.read_csv(CNN_CSV)
        self.assertEqual(load_nlp().rows[0]["ClaimID"], raw_nlp.loc[0, "ClaimID"])
        self.assertAlmostEqual(load_nlp().rows[0]["p_text_fraud"], raw_nlp.loc[0, "p_text_fraud"])
        self.assertEqual(load_cnn().rows[0]["image_id"], raw_cnn.loc[0, "image_id"])
        self.assertAlmostEqual(load_cnn().rows[0]["dent_score"], raw_cnn.loc[0, "dent_score"])

    @unittest.skipUnless(
        NLP_CSV.is_file() and CNN_CSV.is_file(), "local prediction CSVs not provisioned"
    )
    def test_filters_do_not_modify_rows(self):
        nlp = service.nlp_rows(label="1", limit=5)
        self.assertLessEqual(len(nlp["rows"]), 5)
        self.assertTrue(all(row["FraudLabel"] == 1 for row in nlp["rows"]))
        cnn = service.cnn_rows(exact="1", limit=5)
        self.assertLessEqual(len(cnn["rows"]), 5)
        self.assertTrue(all(row["exact_match"] == 1 for row in cnn["rows"]))


class RandomForestTests(unittest.TestCase):
    def test_prediction_delegates_to_existing_model(self):
        result = predict_from_form(dict(RF_DEFAULT_VALUES))
        self.assertIn(result["prediction"], {"Fraud", "Non-Fraud"})
        self.assertIn("fraud_probability", result)
        self.assertEqual(result["threshold"], 0.5)

    def test_winner_pipeline_and_contract(self):
        contract_path = (
            PROJECT_ROOT
            / "models"
            / "candidates"
            / "random_forest_v2"
            / "feature_names.json"
        )
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        expected = contract["input_feature_names"]
        self.assertEqual(len(expected), 23)
        self.assertEqual(list(RF_DEFAULT_VALUES), expected)
        self.assertEqual(list(rf_adapter.expected_columns()), expected)

        metadata = rf_adapter.rf_metadata()
        self.assertEqual(metadata["winner"], "rf_tuned_contract_23")
        self.assertEqual(metadata["feature_contract"], "contract_23")
        self.assertEqual(metadata["threshold"], 0.5)
        self.assertTrue(
            all(
                "candidates/random_forest_v2" in path
                for path in metadata["source_files"]
                if path != "predict.py"
            )
        )

        params = metadata["model_parameters"]
        self.assertEqual(params["n_estimators"], 400)
        self.assertEqual(params["max_depth"], 30)
        self.assertEqual(params["max_features"], 0.3)
        self.assertEqual(params["min_samples_split"], 20)
        self.assertEqual(params["min_samples_leaf"], 8)


if __name__ == "__main__":
    unittest.main()
