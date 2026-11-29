import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Load the frozen RF v2 winner. The saved pipeline already contains its fitted
# preprocessing; no external transform() is applied here.
BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_DIR = BASE_DIR / "models" / "candidates" / "random_forest_v2"

model = joblib.load(CANDIDATE_DIR / "pipeline.pkl")
threshold = joblib.load(CANDIDATE_DIR / "threshold.pkl")
preprocessor = model.named_steps["preprocess"]  # metadata only


def predict_fraud(claim_data):
    """
    Predict whether an insurance claim is potentially fraudulent.
    """

    # Get the expected input columns
    expected_columns = preprocessor.feature_names_in_

    # Check missing features
    missing_columns = [
        col for col in expected_columns if col not in claim_data
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    # Prepare the raw 23-column contract frame in the frozen feature order.
    data = pd.DataFrame(
        [claim_data],
        columns=expected_columns
    )

    # Mirror the deterministic, target-independent sentinel recoding used
    # before the frozen pipeline was fitted. No fitted state is involved.
    for column in ("MonthClaimed", "DayOfWeekClaimed"):
        if column in data.columns:
            data[column] = data[column].replace("0", np.nan)

    # The pipeline applies its own fitted preprocessing; do not transform twice.
    probability = model.predict_proba(data)[0, 1]

    # Apply threshold
    prediction = int(probability >= threshold)

    return {
        "prediction": "Fraud" if prediction == 1 else "Non-Fraud",
        "fraud_probability": round(float(probability), 4),
        "threshold": threshold
    }
