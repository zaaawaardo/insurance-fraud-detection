"""Read-only configuration for the integration application.

Every path below points at an existing file. Nothing in this module creates,
writes, renames, or deletes anything.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NLP_CSV = PROJECT_ROOT / "DATA" / "predictions" / "nlp" / "text_oof_scores.csv"
CNN_CSV = PROJECT_ROOT / "DATA" / "predictions" / "cnn" / "cnn_test_predictions.csv"
TABULAR_CSV = PROJECT_ROOT / "DATA" / "row" / "insurance_claims" / "fraud_oracle.csv"
MANIFEST_PATH = PROJECT_ROOT / "config" / "artifact_hashes.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Exact schemas of the two supplied prediction files. Extra/missing columns are
# reported as validation errors rather than silently accepted.
NLP_COLUMNS = (
    "row_id",
    "ClaimID",
    "Description",
    "FraudLabel",
    "split",
    "p_text_fraud",
)
CNN_COLUMNS = (
    "image_id",
    "true_damage_types",
    "predicted_damage_types",
    "exact_match",
    "dent_true",
    "dent_score",
    "scratch_true",
    "scratch_score",
    "crack_true",
    "crack_score",
    "glass_shatter_true",
    "glass_shatter_score",
    "lamp_broken_true",
    "lamp_broken_score",
    "tire_flat_true",
    "tire_flat_score",
)

DAMAGE_TYPES = (
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "lamp_broken",
    "tire_flat",
)

RF_NUMERIC_FEATURES = (
    "WeekOfMonth",
    "WeekOfMonthClaimed",
    "Deductible",
    "DriverRating",
    "Year",
)

# Defaults mirror the existing test_prediction.py sample. They are form defaults
# only; no value is used to fabricate a prediction for the NLP/CNN modules.
RF_DEFAULT_VALUES = {
    "Month": "Dec",
    "WeekOfMonth": 2,
    "DayOfWeek": "Monday",
    "Make": "Honda",
    "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Tuesday",
    "MonthClaimed": "Dec",
    "WeekOfMonthClaimed": 2,
    "Sex": "Female",
    "MaritalStatus": "Single",
    "PolicyType": "Sedan - Collision",
    "VehiclePrice": "20000 to 29000",
    "Deductible": 400,
    "DriverRating": 1,
    "Days_Policy_Accident": "more than 30",
    "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "none",
    "AgeOfVehicle": "7 years",
    "AgeOfPolicyHolder": "26 to 30",
    "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle",
    "Year": 1995,
    "VehicleCategory": "Sport",
}

INDEPENDENCE_NOTICE = (
    "These results come from three models trained on different datasets. "
    "They are independent assessments and are NOT combined into one fraud "
    "prediction. There is no verified mapping between PolicyNumber, ClaimID "
    "and image_id, so records must not be linked across modules."
)

# Frozen RF v2 winner metrics from models/candidates/random_forest_v2/final_report.json.
# Shown as reference only; the application does not recompute or overwrite them.
DOCUMENTED_RF_METRICS = {
    "source": "models/candidates/random_forest_v2/final_report.json (holdout_results.rf_tuned_contract_23)",
    "winner": "rf_tuned_contract_23",
    "threshold": 0.5,
    "accuracy": 0.829118028534371,
    "fraud_precision": 0.14375,
    "fraud_recall": 0.372972972972973,
    "fraud_f1": 0.2075187969924812,
    "roc_auc": 0.7413329852791736,
    "pr_auc": 0.13716747719719583,
    "specificity": 0.8582269748189031,
    "mcc": 0.15144557725448718,
    "brier": 0.13482397472352842,
    "confusion_matrix": [[2488, 411], [116, 69]],
    "fraud_detected": "69 of 185 actual fraud claims",
    "caveat": (
        "Single frozen-holdout evaluation of rf_tuned_contract_23 at the fixed "
        "0.50 threshold; the holdout is untouched by tuning but is not a future "
        "independent dataset. No selection used holdout data."
    ),
}

MAX_OPTIONS_PER_FIELD = 60
DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 200
