# PROJECT_HANDOFF — Vehicle Image Module

_Last updated: 2026-11-24. Owner: Mohamed Abdelhak (image processing + CNN)._

This file replaces the old `image_detection/PROJECT_HANDOFF.md`. The standalone
`image_detection/` folder was migrated into the root project layout so there is one
copy of the code. Read this file before continuing the image work.

---

## 1. Objective and scope

Given a photo of a damaged vehicle, return:

```json
{
  "image": "car.jpg",
  "detections": [
    {
      "part": "Front-door",
      "damage_type": "dent",
      "confidence": 0.83,
      "bbox": [120.0, 240.0, 410.0, 520.0]
    }
  ]
}
```

* Multiple detections per image.
* Unknown part/bbox values → `null`.
* Scope: **only the image module**. Text (`src/text_model/`) and tabular
  (`src/fraud_model/`) belong to the other two students and must not be overwritten.
* Public interface: `from src.inference.predict import analyze_image`.

Pipeline:

| Task | Model | Status |
|---|---|---|
| A. Damage detection | YOLO11n on CarDD (6 classes) | trained 100 epochs; test mAP50 0.7091 |
| B. Part detection | YOLO11n on 21-class part package | trained 100 epochs; test mAP50 0.8882 |
| C. Damage → part | containment overlap heuristic | implemented |
| D. CNN baseline | ResNet-18 multi-label on CarDD | trained on T4; test macro-F1 0.8171 |

---

## 2. Constraints and decisions

* **Do not train on the local laptop.** It is an Arch Linux / Intel i5-1135G7 /
  Iris Xe / 16 GB RAM machine with no NVIDIA GPU. Train on Google Colab or Kaggle.
* **Do not invent datasets, annotations, results or metrics.** If a model is not
  trained, write "not measured".
* **Preserve other members' work.** `src/text_model/` and `src/fraud_model/` are
  placeholders owned by others; do not replace them.
* **No duplicated projects.** `image_detection/` was merged into the root tree
  (`src/data`, `src/detection`, `src/evaluation`, `src/inference`, `src/preprocessing`,
  `scripts`, `tests`, `notebooks`) and removed.
* **Symlink processed images by default** (`--copy` for a portable tree) to avoid
  duplicating ~9 GB of raw data.
* **CarDD keeps its official split.** The part/damage packages use a shared
  seed-42 70/15/15 split keyed on the canonical file name so the 441 paired images
  never leak across splits.

---

## 3. Environment

Verified locally:

* Python 3.14.8, local `.venv` (git-ignored).
* Installed for CPU work: numpy, pillow, matplotlib, pandas, pyyaml, pytest.
* `python -m pytest -q tests/test_image_model.py tests/test_data_loading.py
  tests/test_prediction_pipeline.py` → **22 passed, 1 skipped**. The skip is the
  ResNet-18 test, which requires torch/torchvision. The full suite also collects
  `tests/test_text_model.py`, which needs `joblib` (not installed locally).
* Torch, torchvision, ultralytics and scikit-learn are **optional** and commented out
  in `requirements.txt`; install them on Colab/Kaggle only.

Setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Actual repository layout (image module)

```text
src/
├── config.py
├── data/
│   ├── load_data.py
│   ├── preprocess_images.py
│   ├── annotation_reader.py
│   ├── dataset_inspector.py
│   ├── annotation_converter.py
│   ├── dataset_splitter.py
│   ├── load_cardd.py
│   ├── load_car_parts.py
│   └── visualize_annotations.py
├── preprocessing/
│   ├── image_preprocessing.py
│   └── augmentation.py
├── image_model/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── detection/
│   ├── damage_detector.py
│   ├── part_detector.py
│   └── associate.py
├── evaluation/
│   ├── classification_metrics.py
│   ├── detection_metrics.py
│   └── visualize_results.py
└── inference/
    ├── predict.py
    └── output_formatter.py

scripts/
├── check_environment.py
├── inspect_dataset.py
└── prepare_image_data.py

tests/
├── test_data_loading.py
├── test_image_model.py
└── test_prediction_pipeline.py

notebooks/
├── 01_image_exploration.ipynb
├── 01_image_annotation_analysis.ipynb
└── 04_image_training_colab.ipynb
```

Other relevant files:

* `data/README.md` — dataset paths, verified counts, license notes, processed outputs.
* `docs/architecture.md` — module architecture and integration contract.
* `docs/cnn_documentation.md` — CNN implementation details.
* `reports/results/cnn_results.md` — results file (CNN + detector metrics recorded).
* `reports/results/metrics/*_inspection.{md,json}` — measured dataset reports.
* `data/processed/images/` — generated YOLO datasets (git-ignored).

---

## 5. Verified dataset status

Raw data lives in `data/raw/vehicle_images/` and is **not committed**.

### CarDD COCO

| Property | Measured |
|---|---|
| Root | `data/raw/vehicle_images/CarDD_release/CarDD_COCO` |
| Images | 4000 |
| Annotations | 8740 |
| Format | COCO JSON |
| Classes | dent, scratch, crack, glass shatter, lamp broken, tire flat |
| Split | train 2816 / val 810 / test 374 (official) |
| Corrupted / duplicates | 0 / 0 |

### Car Parts / Car Damages (Supervisely)

| Property | Measured |
|---|---|
| Root | `data/raw/vehicle_images/Car parts and car damages dataset` |
| Photographs | 1812 (998 part + 814 damage) |
| Polygons | 24 851 (15 767 part + 9084 damage) |
| Part classes | 21 |
| Damage classes | 8 |
| Paired images | 441 byte-identical, kept in the same split |
| Corrupted / near duplicates | 0 / 0 |

**Important:** the folder names are inverted. `Car parts dataset` contains **damage**
classes; `Car damages dataset` contains **part** classes. The inspector prints a warning
and all code infers roles from class names. Overrides go in
`src/config.py::CATEGORY_KIND_OVERRIDES`.

Two degenerate line-shaped polygons in the damage package are skipped, so 9084 polygons
become 9082 YOLO boxes.

Full reports:

* `reports/results/metrics/cardd_inspection.md`
* `reports/results/metrics/car_parts_and_damages_inspection.md`

---

## 6. Completed work

1. Migrated the standalone image module into the root layout; removed duplication.
2. Generic annotation reader (COCO, Supervisely, LabelMe, VOC, CVAT, YOLO) with
   mask-folder exclusion and extra-field/tag scanning.
3. Dataset inspector run on the **real** datasets; reports and class-distribution
   figures generated.
4. YOLO converter + leakage-safe splitter. Built:
   * `cardd`: 4000 images / 8740 boxes (official split);
   * `car_parts`: 998 images / 15 767 boxes (704/145/149);
   * `car_damages_extra`: 814 images / 9082 boxes (569/123/122).
   * Validated: every label line well-formed, 0 split leakage, 441 paired images share
     one split (`data/processed/images/paired_images.json`).
5. YOLO11n damage/part wrappers, containment-based association, output formatter,
   public `analyze_image()`, explicit error paths when weights are missing.
6. CNN baseline: multi-label CarDD dataset, ResNet-18/small CNN, training loop with AMP
   + early stopping, evaluation with NumPy metrics, prediction.
7. Tests: 22 passed, 1 skipped (image/data/pipeline suite). Notebooks updated; new
   Colab training recipe added.
8. Documentation: `README.md`, `data/README.md`, `docs/architecture.md`,
   `docs/cnn_documentation.md`, `reports/results/cnn_results.md`, this file.

---

## 7. Remaining gaps

* **All image models are trained and evaluated on test.** The damage detector
  (100 epochs, T4/CPU Colab sessions) scored mAP50 0.7091 / mAP50-95 0.5585 on the
  CarDD test split; the part detector (100 epochs, T4) scored mAP50 0.8882 /
  mAP50-95 0.6548 on the Car Parts test split. The CNN baseline stopped early at
  epoch 17 (best epoch 12, val macro-F1 0.8410) and scored test macro-F1 0.8171 /
  exact-match 0.6337 on 374 images. All numbers are in `reports/results/`.
* **Weights are git-ignored but restored locally.** The CNN is at
  `models/cnn/cardd_cnn.pt`, the damage detector at
  `models/damage_detection/yolo11n_cardd.pt`, and the part detector at
  `models/part_detection/yolo11n_parts.pt`. They came from the Colab/Drive artefacts;
  `analyze_image()` can now run locally without retraining.
* **Crack is a known weak class, not fraud evidence.** It is rare (898/8740 CarDD
  annotations, 48/374 test images, 70/785 detector test instances) and thin, giving
  CNN F1 0.6452 / detector mAP50 0.36. Keep it recorded as a limitation; any future
  fraud-consistency rule must use dent, scratch, glass shatter and tire flat instead.
* **No demo app / integration pipeline** (owned by the shared integration work).
* **Text and tabular models were trained by the other students.** Their measured
  metrics are in `reports/results/nlp_results.md` and `README_TABULAR.md`; they are
  modest and are outside this image module's scope.

---

## 8. Current status

| Phase | Status |
|---|---|
| 1 Project setup | COMPLETED |
| 2 Dataset exploration | COMPLETED on real data |
| 3 Data preparation | COMPLETED (YOLO datasets built + validated) |
| 4 Model implementation | COMPLETED (both YOLO detectors + ResNet-18 CNN trained on Colab T4) |
| 5 Evaluation | COMPLETED for image models on test; text/tabular metrics recorded separately |
| 6 Inference interface | IMPLEMENTED; all image weights restored locally |

---

## 9. Next steps

1. **Training is complete.** The reproducible GPU run is recorded in
   `notebooks/04_image_training_colab.ipynb`: restore code/datasets from Drive,
   recreate symlinks, run `scripts/prepare_image_data.py` **without** `--copy`, then
   train the two YOLO detectors and the ResNet-18 CNN.
2. **Weights are restored.** All three checkpoints are in `models/`:
   `models/cnn/cardd_cnn.pt`, `models/damage_detection/yolo11n_cardd.pt` and
   `models/part_detection/yolo11n_parts.pt`.
3. **Results are recorded.** `reports/results/` contains the detector test/val JSONs,
   `cnn_eval_test.json`, `cnn_history.json` and `cnn_results.md`. The six CNN
   confusion figures are in `reports/figures/cnn/`. Never replace measured values
   with expected ones.
4. **Smoke-test inference** with a real photo:
   ```python
   from src.inference.predict import analyze_image
   print(analyze_image("path/to/car.jpg"))
   ```
   Verify the schema, bbox coordinates and confidence values.
5. **Integration:** expose `analyze_image()` output to
   `src/integration/feature_fusion.py` now that all model outputs exist.

---

## 10. Commands

```bash
# CPU: inspect data and run tests
source .venv/bin/activate
python scripts/inspect_dataset.py cardd --samples 6
python scripts/inspect_dataset.py car_parts_and_damages --samples 6
python scripts/prepare_image_data.py
python -m pytest -q

# GPU (Colab/Kaggle): see notebooks/04_image_training_colab.ipynb
python -m src.image_model.train --epochs 20 --batch-size 32 --backbone resnet18 --pretrained
python -m src.image_model.evaluate --split test

# CLI inference (after weights exist)
python -m src.inference.predict path/to/car.jpg
```

---

## 11. Instructions to the next AI

1. Read this file, `data/README.md`, `docs/architecture.md` and
   `reports/results/cnn_results.md` before changing anything.
2. Inspect existing files and trust verified outputs over assumptions.
3. Do not retrain locally; do not fabricate metrics or model capabilities.
4. Keep `README.md` updated whenever behaviour, paths or status change.
5. Preserve `src/text_model/` and `src/fraud_model/` (other owners).
6. Continue from the first unfinished item in section 9.
