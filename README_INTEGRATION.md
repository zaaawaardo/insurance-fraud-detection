# Putting the three models together

The project has three models, but they were built on three unrelated datasets:

| Model | Dataset | Main identifier | Output |
|---|---|---|---|
| Text | `train_claims.csv`, `test_claims.csv` | `ClaimID` (`CLM-...`) | `p_text_fraud` |
| Tabular | `fraud_oracle.csv` | `PolicyNumber` | fraud probability |
| Image | CarDD and the car parts/damages photos | none | damage types and confidences |

There is no shared claim ID, and no dataset contains all three modalities. The image model also has no trained weights in this repo, and neither image dataset has fraud or severity labels.

Because of that, we do not merge the outputs into one fraud probability. There is no honest way to do that with this data. Instead, `src/integration/triage.py` scores a claim with each model and shows the results side by side.

```python
from src.integration.triage import assess_claim

result = assess_claim(
    description="Rear-ended at a red light, police report filed.",
    tabular={...23 columns expected by models/preprocessor.pkl...},
    image_path="photos/vehicle.jpg",   # optional
)
```

The result looks like this:

```json
{
  "text": {"p_text_fraud": 0.0753, "label": "OK", "threshold": 0.1096},
  "tabular": {"fraud_probability": 0.31, "prediction": "Non-Fraud", "threshold": 0.4},
  "image": {"status": "unavailable", "reason": "No image model weights found..."},
  "flags": {"text_suspicious": false, "tabular_fraud": false, "image_damage_detected": null},
  "note": "Independent signals from models trained on different datasets; no combined probability."
}
```

The image part is optional. If the weights are missing, it returns `"status": "unavailable"` instead of making up detections.

## Turning on the image branch

Train the image model on Colab or Kaggle as described in `reports/results/cnn_results.md`, then put the weights at `models/damage_detection/yolo11n_cardd.pt` (YOLO, preferred) or `models/cnn/cardd_cnn.pt` (CNN fallback). After that, `assess_claim` fills the `image` object with damage types.

Those are damage descriptions, not a fraud probability. Severity is always `"unknown"` because neither image dataset has severity labels.

## What real fusion would take

To train a proper multimodal model, you need one dataset where the same claims have a description, tabular fields, photos and a fraud label. We do not have that.

If such a dataset becomes available, the usual approach is to generate out-of-fold predictions from each base model and fit a small stacker on those scores. The base models' test predictions still need to stay separate from the stacker's training data. Until then, decision-level triage is the honest option.
