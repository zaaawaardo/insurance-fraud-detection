import joblib
import pandas as pd
from pathlib import Path

# Load saved files
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

model = joblib.load(MODELS_DIR / "random_forest_model.pkl")
preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
threshold = joblib.load(MODELS_DIR / "threshold.pkl")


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

    # Prepare input data
    data = pd.DataFrame(
        [claim_data],
        columns=expected_columns
    )

    # Preprocessing
    processed_data = preprocessor.transform(data)

    # Calculate fraud probability score
    probability = model.predict_proba(processed_data)[0, 1]

    # Apply threshold
    prediction = int(probability >= threshold)

    return {
        "prediction": "Fraud" if prediction == 1 else "Non-Fraud",
        "fraud_probability": round(float(probability), 4),
        "threshold": threshold
    }
