# RF v2 Improvement Report

## 1. Frozen winner on the holdout

`rf_tuned_contract_23` was frozen from development CV only and evaluated on the untouched holdout exactly once, at fixed threshold 0.50: accuracy 0.8291, precision 0.1437, recall 0.3730, F1 0.2075, ROC-AUC 0.7413, PR-AUC 0.1372, MCC 0.1514, Brier 0.1348.
Confusion matrix `[[TN FP], [FN TP]]`: [[2488, 411], [116, 69]]

## 2. Improvements made

Preprocessing and model were placed in a single sklearn Pipeline. Imputation, numeric scaling and one-hot encoding are fitted only on development data / training folds. The 23-feature deployed input contract is preserved. Deterministic sentinel recoding was applied before splitting.

## 3. Best hyperparameters

Selected candidate: `rf_tuned_contract_23`

```json
{
  "n_estimators": 400,
  "min_samples_split": 20,
  "min_samples_leaf": 8,
  "max_features": 0.3,
  "max_depth": 30,
  "criterion": "gini",
  "class_weight": "balanced",
  "bootstrap": true
}
```

## 4. Cross-validation results

RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42.

| Candidate | CV PR-AUC mean | PR-AUC std | ROC-AUC mean | F1@0.5 mean | Eligible |
|---|---:|---:|---:|---:|---|
| extra_trees_tuned | 0.1753 | 0.0206 | 0.7426 | 0.2130 | True |
| hist_gradient_boosting_tuned | 0.1667 | 0.0191 | 0.7505 | 0.0035 | True |
| logistic_regression_tuned | 0.1448 | 0.0128 | 0.7226 | 0.0000 | True |
| rf_baseline_config | 0.1596 | 0.0219 | 0.7286 | 0.1810 | True |
| rf_previous_candidate | 0.1716 | 0.0222 | 0.7384 | 0.2122 | True |
| rf_tuned_contract_23 | 0.1777 | 0.0237 | 0.7473 | 0.2157 | True |
| rf_tuned_no_vehicle_category | 0.1710 | 0.0202 | 0.7461 | 0.2175 | True |
| rf_tuned_with_age_experimental | 0.1773 | 0.0184 | 0.7445 | 0.2215 | False |

## 5. Threshold explanation

A fixed threshold of 0.50 was pre-registered and used for every development OOF metric and for the single holdout evaluation. No OOF maximum-F1 threshold search was performed, and no holdout result influenced any selection.

| Candidate | OOF threshold | OOF precision | OOF recall | OOF F1 | OOF FPR | OOF FNR |
|---|---:|---:|---:|---:|---:|---:|
| extra_trees_tuned | 0.50 | 0.1427 | 0.4173 | 0.2126 | 0.1596 | 0.5827 |
| hist_gradient_boosting_tuned | 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| logistic_regression_tuned | 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.0001 | 1.0000 |
| rf_baseline_config | 0.50 | 0.2103 | 0.1599 | 0.1817 | 0.0382 | 0.8401 |
| rf_previous_candidate | 0.50 | 0.1810 | 0.2818 | 0.2205 | 0.0811 | 0.7182 |
| rf_tuned_contract_23 | 0.50 | 0.1484 | 0.3916 | 0.2152 | 0.1430 | 0.6084 |
| rf_tuned_no_vehicle_category | 0.50 | 0.1505 | 0.3930 | 0.2176 | 0.1411 | 0.6070 |
| rf_tuned_with_age_experimental | 0.50 | 0.1585 | 0.3808 | 0.2238 | 0.1286 | 0.6192 |

## 6. Confusion matrix

Holdout confusion matrix for `rf_tuned_contract_23` at the fixed threshold 0.50:

| TN | FP | FN | TP |
|---:|---:|---:|---:|
| 2488 | 411 | 116 | 69 |

## 7. Independent holdout results

| Candidate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Specificity | MCC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rf_tuned_contract_23 | 0.8291 | 0.1437 | 0.3730 | 0.2075 | 0.7413 | 0.1372 | 0.8582 | 0.1514 | 0.1348 |

Holdout rows: 3084; fraud cases: 185.

## 8. Baseline vs improved model comparison

No comparative improvement claim is made from this run: only the frozen winner was evaluated on the holdout. The development-only comparison of all eight candidates remains in `experiments/rf_v2/cv_comparison.json`.

Improvement claimed: **not evaluated**

## 9. Potential data leakage issues

- Imputation, scaling and one-hot encoding are fitted inside each CV fold via a Pipeline.
- Deterministic sentinel recoding (Age=0, MonthClaimed='0', DayOfWeekClaimed='0') was applied before splitting; it uses no fitted statistics.
- Post-investigation/identifier fields (PolicyNumber, Fault, RepNumber, PoliceReportFiled, WitnessPresent, AgentType, NumberOfSuppliments) were excluded.
- Development rows only are loaded before the freeze; holdout indices, rows and labels are read only after frozen configuration and winner artifacts are saved.
- Only the frozen winner is evaluated on the holdout, once, at fixed threshold 0.50; no threshold or candidate selection uses holdout data.

## 10. Limitations and recommendations

- This holdout is a new random split from the same dataset, not independent future data. A truly independent evaluation needs later labeled claims.
- The holdout contains only 185 fraud cases, so metric uncertainty is substantial.
- The Age experimental candidate is reported in CV but never eligible for deployment because it changes the 23-feature input contract.
- VehicleCategory is deterministic from PolicyType; the no-vehicle-category variant was tested in CV while preserving the 23-field input contract.
- Do not integrate the candidate into the dashboard until a stakeholder decision is made; the dashboard and predict.py remain untouched.
- Monitor calibration and drift after deployment; revisit the fixed threshold when new labeled data arrives.

## Files created

- `models/candidates/random_forest_v2/frozen_configuration.json`
- `models/candidates/random_forest_v2/pipeline.pkl`
- `models/candidates/random_forest_v2/preprocessor.pkl`
- `models/candidates/random_forest_v2/threshold.pkl`
- `models/candidates/random_forest_v2/best_hyperparameters.json`
- `models/candidates/random_forest_v2/feature_names.json`
- `models/candidates/random_forest_v2/holdout_predictions.csv`
- `models/candidates/random_forest_v2/threshold_selection.json`
- `models/candidates/random_forest_v2/evaluation_metrics.json`
- `models/candidates/random_forest_v2/training_configuration.json`
- `models/candidates/random_forest_v2/reproducibility.json`
- `models/candidates/random_forest_v2/final_report.md`
- `models/candidates/random_forest_v2/final_report.json`
