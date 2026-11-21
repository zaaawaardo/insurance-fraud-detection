# Image Model Results (CNN baseline + YOLO11n detectors)

_Owner: Mohamed Abdelhak. Last updated: 2026-11-13._

> ## Status: NOT TRAINED
>
> No model has been trained and **no performance metric has been measured**. This
> project deliberately does not train on the local laptop (no NVIDIA GPU). All numbers
> below are **dataset statistics**, not model results. Model metrics must be filled in
> only from a real Colab/Kaggle run.

---

## 1. Verified dataset statistics

Source: `reports/results/metrics/*_inspection.{md,json}` and
`data/processed/images/manifest.json`. See `data/README.md` for details.

### CarDD (primary damage dataset)

| Property | Value |
|---|---|
| Images | 4000 |
| Annotations | 8740 |
| Classes | 6 |
| Official split | 2816 train / 810 val / 374 test |
| Corrupted images | 0 |

| Class | Annotations |
|---|---:|
| scratch | 3595 |
| dent | 2543 |
| crack | 898 |
| lamp broken | 704 |
| glass shatter | 681 |
| tire flat | 319 |

### Car Parts / Car Damages (optional part detector + extra damage data)

| Property | Value |
|---|---|
| Vehicle photographs | 1812 |
| Part polygons | 15767 (21 classes) |
| Damage polygons | 9084 (8 classes) |
| Images in both packages | 441 (kept in the same split) |
| Severity labels | none |

Processed split sizes:

| Dataset | Role | Train | Val | Test | Boxes |
|---|---|---:|---:|---:|---:|
| `cardd` | damage | 2816 | 810 | 374 | 8740 |
| `car_parts` | part | 704 | 145 | 149 | 15767 |
| `car_damages_extra` | damage (extra) | 569 | 123 | 122 | 9082 |

---

## 2. Model results

### 2.1 CNN baseline (ResNet-18, multi-label, CarDD)

| Metric | Value |
|---|---|
| Macro-F1 | **not measured** |
| Exact-match accuracy | **not measured** |
| Per-class precision/recall/F1 | **not measured** |
| Checkpoint | **none** (`models/cnn/cardd_cnn.pt` does not exist) |

The architecture, training loop and evaluation code are implemented and unit-tested
(`docs/cnn_documentation.md`). They produce metrics only when run on a GPU.

### 2.2 YOLO11n damage detector (CarDD)

| Metric | Value |
|---|---|
| mAP@0.5 | **not measured** |
| mAP@0.75 | **not measured** |
| Per-class AP | **not measured** |
| Weights | **none** (`models/damage_detection/yolo11n_cardd.pt` does not exist) |

### 2.3 YOLO11n part detector (21 classes)

| Metric | Value |
|---|---|
| mAP@0.5 | **not measured** |
| Per-class AP | **not measured** |
| Weights | **none** (`models/part_detection/yolo11n_parts.pt` does not exist) |

### 2.4 Severity classification

**Not applicable.** Neither dataset contains severity labels (no class, field or tag).
The inference output therefore always contains `"severity": "unknown"`.
Do not report severity accuracy.

---

## 3. How to produce the real results

Run `notebooks/04_image_training_colab.ipynb` on Google Colab or Kaggle with a GPU.
Equivalent commands:

```bash
# 0) environment (Colab/Kaggle, GPU runtime)
pip install ultralytics scikit-learn
python scripts/check_environment.py

# 1) build YOLO datasets (use --copy on Colab)
python scripts/prepare_image_data.py --copy

# 2) train the damage detector
python - <<'PY'
from src.detection.damage_detector import DamageDetector
DamageDetector().train("data/processed/images/cardd/data.yaml",
                       epochs=100, imgsz=640, batch=16, name="damage_detection")
PY

# 3) train the part detector (optional)
python - <<'PY'
from src.detection.part_detector import PartDetector
PartDetector().train("data/processed/images/car_parts/data.yaml",
                     epochs=100, imgsz=640, batch=16, name="part_detection")
PY

# 4) CNN baseline
python -m src.image_model.train --epochs 20 --batch-size 32 --backbone resnet18 --pretrained
python -m src.image_model.evaluate --split test

# 5) detector evaluation on the test split
python - <<'PY'
import json
from pathlib import Path
from ultralytics import YOLO

out = Path("reports/results"); out.mkdir(parents=True, exist_ok=True)
for name, weights, data in [
    ("cardd", "models/damage_detection/yolo11n_cardd.pt", "data/processed/images/cardd/data.yaml"),
    ("car_parts", "models/part_detection/yolo11n_parts.pt", "data/processed/images/car_parts/data.yaml"),
]:
    metrics = YOLO(weights).val(data=data, split="test")
    (out / f"detection_{name}_test.json").write_text(json.dumps(metrics.results_dict, indent=2))
    print(name, metrics.results_dict)
PY
```

Copy the resulting weights to:

```text
models/damage_detection/yolo11n_cardd.pt
models/part_detection/yolo11n_parts.pt
models/cnn/cardd_cnn.pt
```

Then `src.inference.predict.analyze_image()` works locally without retraining.

---

## 4. Evaluation protocol (what will be reported)

* **Detectors:** per-class precision, recall, AP@0.5, mAP@0.5, mAP@0.75 on the test
  split; inference time with the hardware stated.
* **CNN:** per-class precision/recall/F1, macro-F1, exact-match accuracy; threshold
  selected on validation, then applied once to test.
* **Severity:** not evaluated (no labels).
* Every table must state the split, checkpoint path, threshold and hardware.

---

## 5. Notes and caveats

* The CNN is a **classification baseline**: it cannot localise damage and is not the
  primary pipeline.
* Part association is a geometric containment heuristic, not a learned model; report
  its overlap score when discussing part accuracy.
* CarDD and the extra damage package use different class names, so their metrics are
  reported separately.
* Two degenerate line-shaped polygons are skipped in `car_damages_extra`, so 9084
  polygons become 9082 YOLO boxes.
* The 441 paired part/damage images are kept in the same split, so no metric is
  inflated by duplicate leakage.
