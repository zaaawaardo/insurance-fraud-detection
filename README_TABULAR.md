# Tabular Data – Insurance Fraud Detection

## 1. Objective
This module aims to detect potentially fraudulent insurance claims using tabular data and a Random Forest classification model.

## 2. Dataset
- Dataset: `fraud_oracle.csv`
- Number of records: 15,420
- Number of original features: 33
- Target: `FraudFound_P`
  - 0: Non-Fraud
  - 1: Fraud

## 3. Preprocessing
The preprocessing steps include:
- Removing identifiers and features that may cause data leakage.
- Handling invalid values.
- Removing the `Age` feature from the final model.
- Splitting the data into training and testing sets using stratification.
- Handling missing values using imputation.
- Encoding categorical variables using One-Hot Encoding.

Final input features: 23  
Features after preprocessing: 128

## 4. Model
Algorithm: Random Forest Classifier

Selected parameters:
- n_estimators: 100
- max_depth: 20
- min_samples_split: 5
- min_samples_leaf: 2
- class_weight: balanced
- random_state: 42

Decision threshold: 0.4

## 5. Evaluation
Test set: 3,084 records.

| Metric | Non-Fraud | Fraud |
|---|---:|---:|
| Precision | 0.96 | 0.13 |
| Recall | 0.79 | 0.50 |
| F1-score | 0.87 | 0.21 |

Accuracy: 0.77

The model detected 93 fraudulent claims out of 185 actual fraudulent claims.

The model is intended to support claim review and prioritization, not to make automatic fraud decisions.

## 6. Saved Model Files
The `models/` directory contains:
- `random_forest_model.pkl`
- `preprocessor.pkl`
- `threshold.pkl`

## 7. Prediction
The `predict.py` file provides the `predict_fraud()` function.

Example:

```python
from predict import predict_fraud

result = predict_fraud(sample_claim)
print(result)
```

The function returns the prediction, fraud probability, and decision threshold.

## 8. Limitations
- The dataset is imbalanced.
- Fraud precision remains low.
- The model generates false positive alerts.
- The test set was used in an earlier baseline evaluation, so the final test results are not a completely independent evaluation.

## 9. Conclusion
The tabular module implements a complete machine learning pipeline, including exploration, preprocessing, training, evaluation, model saving, and prediction.