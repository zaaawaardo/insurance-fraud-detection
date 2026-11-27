# Image Model Results (CNN baseline + YOLO11n detectors)

_Owner: Mohamed Abdelhak. Last updated: 2026-11-27._

> ## Status: CNN + BOTH DETECTORS EVALUATED ON TEST
>
> Both YOLO11n detectors were trained for 100 epochs and evaluated on their official
> test splits, and the ResNet-18 CNN baseline was trained on T4 and evaluated once
> on the CarDD test split. Validation metrics are also recorded where measured.
> Nothing on the local laptop was trained. All model numbers come from real
> Colab/Kaggle output; no values are invented.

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

Processed split sizes:

| Dataset | Role | Train | Val | Test | Boxes |
|---|---|---:|---:|---:|---:|
| `cardd` | damage | 2816 | 810 | 374 | 8740 |
| `car_parts` | part | 704 | 145 | 149 | 15767 |
| `car_damages_extra` | damage (extra) | 569 | 123 | 122 | 9082 |

---

## 2. Model results

### 2.1 CNN baseline (ResNet-18, multi-label, CarDD)

Trained from ImageNet-pretrained ResNet-18 on the CarDD train split, batch 32,
AdamW `lr=3e-4`, cosine schedule, AMP on Tesla T4. Configured for 20 epochs;
early stopping fired at epoch 17 because validation macro-F1 did not improve for
5 epochs. The best checkpoint is from epoch 12. Full measured output:
[`cnn_eval_test.json`](cnn_eval_test.json); the same per-class table is exported to
[`cnn_eval_test.csv`](cnn_eval_test.csv). Per-image test predictions (one row per
image with its image id, true/predicted damage types and per-class scores) are in
[`cnn_test_predictions.csv`](cnn_test_predictions.csv). Training history was written
by the Colab run to [`cnn_history.json`](cnn_history.json).

**Test split** (374 images, threshold 0.5), checkpoint
`/content/insurance-fraud-detection/models/cnn/cardd_cnn.pt`, Tesla T4:

| Metric | Value |
|---|---:|
| Macro-F1 | **0.8171** |
| Exact-match accuracy | **0.6337** |
| Samples | 374 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| dent | 0.8208 | 0.9045 | 0.8606 | 157 |
| scratch | 0.8191 | 0.8907 | 0.8534 | 183 |
| crack | 0.6667 | 0.625 | 0.6452 | 48 |
| glass shatter | 0.9571 | 0.9437 | 0.9504 | 71 |
| lamp broken | 0.7077 | 0.7077 | 0.7077 | 65 |
| tire flat | 0.9 | 0.871 | 0.8852 | 31 |

Best validation macro-F1: **0.8410** (epoch 12). The architecture, training
loop and evaluation code are documented in `docs/cnn_documentation.md`.

### 2.2 YOLO11n damage detector (CarDD)

Trained for 100 epochs at `imgsz=640`, starting from `yolo11n.pt`, resumed from a
checkpoint across T4 GPU and CPU Colab sessions. Full measured output:
[`detection_cardd_val.json`](detection_cardd_val.json).

**Validation split** (810 images, 1744 instances), checkpoint
`runs/detect/models/damage_detection/weights/best.pt`:

| Metric | Value |
|---|---:|
| Precision | 0.6970 |
| Recall | 0.6979 |
| mAP@0.5 | 0.7038 |
| mAP@0.5-0.95 | 0.5568 |
| Fitness | 0.5568 |

| Class | Precision | Recall | AP@0.5 | AP@0.5-0.95 |
|---|---:|---:|---:|---:|
| dent | 0.613 | 0.537 | 0.576 | 0.316 |
| scratch | 0.578 | 0.559 | 0.555 | 0.308 |
| crack | 0.398 | 0.350 | 0.265 | 0.123 |
| glass shatter | 0.938 | 0.978 | 0.993 | 0.936 |
| lamp broken | 0.740 | 0.844 | 0.858 | 0.755 |
| tire flat | 0.914 | 0.919 | 0.976 | 0.902 |

**Test split** (374 images, 785 instances), checkpoint
`models/damage_detection/yolo11n_cardd.pt`, Tesla T4, measured output:
[`detection_cardd_test.json`](detection_cardd_test.json).

| Metric | Value |
|---|---:|
| Precision | 0.7087 |
| Recall | 0.6900 |
| mAP@0.5 | 0.7091 |
| mAP@0.5-0.95 | 0.5585 |
| Fitness | 0.5585 |

| Class | Precision | Recall | AP@0.5 | AP@0.5-0.95 |
|---|---:|---:|---:|---:|
| dent | 0.624 | 0.568 | 0.588 | 0.332 |
| scratch | 0.623 | 0.573 | 0.589 | 0.317 |
| crack | 0.427 | 0.357 | 0.360 | 0.189 |
| glass shatter | 0.894 | 1.000 | 0.988 | 0.933 |
| lamp broken | 0.761 | 0.829 | 0.851 | 0.723 |
| tire flat | 0.923 | 0.812 | 0.878 | 0.857 |

Inference speed on T4: 1.8 ms preprocess, 4.2 ms inference, 2.6 ms postprocess
per image.

### 2.3 YOLO11n part detector (21 classes)

Trained for 100 epochs at `imgsz=640` on the Car Parts package. Full measured
output: [`detection_car_parts_val.json`](detection_car_parts_val.json).

**Validation split** (145 images, 2277 instances), checkpoint
`runs/detect/models/part_detection/weights/best.pt`, Tesla T4:

| Metric | Value |
|---|---:|
| Precision | 0.891 |
| Recall | 0.821 |
| mAP@0.5 | 0.879 |
| mAP@0.5-0.95 | 0.658 |

| Class | P | R | AP@0.5 | AP@0.5-0.95 |
|---|---:|---:|---:|---:|
| Back-bumper | 0.964 | 0.843 | 0.915 | 0.746 |
| Back-door | 0.931 | 0.940 | 0.932 | 0.786 |
| Back-wheel | 0.969 | 0.928 | 0.969 | 0.791 |
| Back-window | 0.918 | 0.800 | 0.899 | 0.609 |
| Back-windshield | 0.976 | 0.872 | 0.916 | 0.779 |
| Fender | 0.950 | 0.896 | 0.927 | 0.707 |
| Front-bumper | 0.937 | 0.891 | 0.920 | 0.712 |
| Front-door | 0.962 | 0.923 | 0.950 | 0.817 |
| Front-wheel | 0.960 | 0.962 | 0.986 | 0.821 |
| Front-window | 0.868 | 0.807 | 0.873 | 0.615 |
| Grille | 0.768 | 0.759 | 0.779 | 0.532 |
| Headlight | 0.969 | 0.756 | 0.829 | 0.651 |
| Hood | 0.992 | 0.888 | 0.950 | 0.833 |
| License-plate | 0.691 | 0.647 | 0.731 | 0.540 |
| Mirror | 0.805 | 0.763 | 0.823 | 0.465 |
| Quarter-panel | 0.888 | 0.650 | 0.830 | 0.535 |
| Rocker-panel | 0.906 | 0.897 | 0.940 | 0.676 |
| Roof | 0.839 | 0.770 | 0.877 | 0.441 |
| Tail-light | 0.751 | 0.757 | 0.780 | 0.487 |
| Trunk | 0.694 | 0.529 | 0.643 | 0.423 |
| Windshield | 0.970 | 0.955 | 0.981 | 0.854 |

Inference speed on T4: 1.5 ms preprocess, 5.1 ms inference, 6.8 ms postprocess
per image.

**Test split** (149 images, 2399 instances), checkpoint
`models/part_detection/yolo11n_parts.pt`, Tesla T4, measured output:
[`detection_car_parts_test.json`](detection_car_parts_test.json).

| Metric | Value |
|---|---:|
| Precision | 0.8823 |
| Recall | 0.8364 |
| mAP@0.5 | 0.8882 |
| mAP@0.5-0.95 | 0.6548 |
| Fitness | 0.6548 |

| Class | P | R | AP@0.5 | AP@0.5-0.95 |
|---|---:|---:|---:|---:|
| Back-bumper | 0.966 | 0.727 | 0.856 | 0.623 |
| Back-door | 0.935 | 0.930 | 0.975 | 0.859 |
| Back-wheel | 0.972 | 0.961 | 0.991 | 0.802 |
| Back-window | 0.906 | 0.842 | 0.895 | 0.566 |
| Back-windshield | 0.890 | 0.913 | 0.950 | 0.779 |
| Fender | 0.906 | 0.901 | 0.949 | 0.718 |
| Front-bumper | 0.929 | 0.903 | 0.957 | 0.756 |
| Front-door | 0.987 | 0.964 | 0.987 | 0.866 |
| Front-wheel | 0.960 | 0.970 | 0.978 | 0.805 |
| Front-window | 0.892 | 0.852 | 0.887 | 0.594 |
| Grille | 0.832 | 0.773 | 0.807 | 0.572 |
| Headlight | 0.900 | 0.732 | 0.811 | 0.612 |
| Hood | 0.980 | 0.891 | 0.958 | 0.815 |
| License-plate | 0.686 | 0.689 | 0.738 | 0.511 |
| Mirror | 0.883 | 0.817 | 0.893 | 0.512 |
| Quarter-panel | 0.855 | 0.706 | 0.838 | 0.533 |
| Rocker-panel | 0.901 | 0.933 | 0.951 | 0.644 |
| Roof | 0.809 | 0.802 | 0.836 | 0.413 |
| Tail-light | 0.738 | 0.696 | 0.756 | 0.477 |
| Trunk | 0.672 | 0.585 | 0.651 | 0.402 |
| Windshield | 0.930 | 0.977 | 0.992 | 0.891 |

Inference speed on T4: 2.8 ms preprocess, 8.4 ms inference, 6.4 ms postprocess
per image.

---

## 3. How to produce the real results

Run `notebooks/04_image_training_colab.ipynb` on Google Colab or Kaggle with a GPU.
Equivalent commands:

```bash
# 0) environment (Colab/Kaggle, GPU runtime)
pip install ultralytics scikit-learn
python scripts/check_environment.py

# 1) build YOLO datasets (no --copy when datasets are in local /content)
python scripts/prepare_image_data.py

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

# 4) CNN baseline (best checkpoint selected by validation macro-F1; early stopping patience=5)
python -m src.image_model.train --epochs 20 --batch-size 32 --workers 2 --backbone resnet18 --pretrained --device cuda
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
* **CNN:** per-class precision/recall/F1, macro-F1, exact-match accuracy; fixed
  threshold 0.5 applied once to test (no threshold tuning was performed).
* Every table must state the split, checkpoint path, threshold and hardware.

---

## 5. Notes and caveats

* The CNN is a **classification baseline**: it cannot localise damage and is not the
  primary pipeline.
* **Crack is rare and is a known weak class.** It accounts for 898 of 8740 CarDD
  annotations (~10%), 48 of 374 test images (~13%) and 70 of 785 detector test
  instances (~9%). CNN crack F1 is 0.6452 and detector crack mAP50 is 0.36. Treat it
  as a limitation and **do not use crack detections as fraud evidence**; use dent,
  scratch, glass shatter and tire flat for damage-consistency checks.
* The CNN run stopped early at epoch 17: best validation macro-F1 was 0.8410 at
  epoch 12 and did not improve for 5 subsequent epochs.
* All three image checkpoints are restored locally (git-ignored):
  `models/cnn/cardd_cnn.pt`, `models/damage_detection/yolo11n_cardd.pt` and
  `models/part_detection/yolo11n_parts.pt`. The six CNN confusion figures are in
  `reports/figures/cnn/`.
* Part association is a geometric containment heuristic, not a learned model; report
  its overlap score when discussing part accuracy.
* CarDD and the extra damage package use different class names, so their metrics are
  reported separately.
* Two degenerate line-shaped polygons are skipped in `car_damages_extra`, so 9084
  polygons become 9082 YOLO boxes.
* The 441 paired part/damage images are kept in the same split, so no metric is
  inflated by duplicate leakage.
