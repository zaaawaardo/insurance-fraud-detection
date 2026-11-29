# Insurance Fraud Detection

A three-agent fraud-detection system that combines vehicle-image damage
analysis, claim-text scoring and tabular claim risk. The agents communicate
through a shared blackboard and a rule-based fusion layer. An evidence dashboard
shows the three model outputs separately. No fused model was trained, so no
fused performance is claimed.

## Members and responsibilities

| Member | Short responsibility |
|---|---|
| Abdelhak Mohamed | Image model: datasets, YOLO damage/part detectors, CNN, `analyze_image()`, fusion agents and demo CLI |
| Kelanemer Marouane Khalil | Text model: claim cleaning, TF-IDF + Naive Bayes, `predict_report()` and NLP results |
| Zanaz Ikram | Tabular model and dashboard: claim preprocessing, Random Forest v2, `predict_fraud()` and the evidence dashboard |
