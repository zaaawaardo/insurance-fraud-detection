# PROJECT_HANDOFF — Vehicle Image Module

_Last updated: 2026-11-13. Owner: Mohamed Abdelhak (image processing + CNN)._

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
      "severity": "unknown",
      "confidence": 0.83,
      "bbox": [120.0, 240.0, 410.0, 520.0]
    }
  ]
}
```

* Multiple detections per image.
* Unknown part → `null`; unknown severity → `"unknown"`; unknown bbox → `null`.
* Scope: **only the image module**. Text (`src/text_model/`) and tabular
  (`src/fraud_model/`) belong to the other two students and must not be overwritten.
* Public interface: `from src.inference.predict import analyze_image`.

Pipeline:

| Task | Model | Status |
|---|---|---|
| A. Damage detection | YOLO11n on CarDD (6 classes) | code ready, **not trained** |
| B. Part detection | YOLO11n on 21-class part package | code ready, **not trained** |
| C. Damage → part | containment overlap heuristic | implemented |
| D. Severity | none | **blocked: no labels** |
| E. CNN baseline | ResNet-18 multi-label on CarDD | code ready, **not trained** |

---

## 2. Constraints and decisions

* **Do not train on the local laptop.** It is an Arch Linux / Intel i5-1135G7 /
  Iris Xe / 16 GB RAM machine with no NVIDIA GPU. Train on Google Colab or Kaggle.
* **Do not invent datasets, annotations, results or metrics.** If a model is not
  trained, write "not measured".
* **Do not claim severity prediction.** Neither dataset has severity labels.
* **Preserve other members' work.** `src/text_model/` and `src/fraud_model/` are
  placeholders owned by others; do not replace them.
* **No duplicated projects.** `image_detection/` was merged into the root tree
  (`src/data`, `src/detection`, `src/evaluation`, `src/inference`, `src/preprocessing`,
  `src/severity`, `scripts`, `tests`, `notebooks`) and removed.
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
* `python -m pytest -q` → **23 passed, 1 skipped**. The skip is the ResNet-18 test,
  which requires torch/torchvision.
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
├── severity/
│   ├── severity_labels.py
│   └── severity_classifier.py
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
* `reports/results/cnn_results.md` — results file (currently "not trained").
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
| Severity | none |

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
| Severity | none |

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
   mask-folder exclusion and severity-field/tag scanning.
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
7. Severity modules with a strict "unavailable" contract (always `"unknown"`, training
   raises a clear error).
8. Tests: 23 passed, 1 skipped. Notebooks updated; new Colab training recipe added.
9. Documentation: `README.md`, `data/README.md`, `docs/architecture.md`,
   `docs/cnn_documentation.md`, `reports/results/cnn_results.md`, this file.

---

## 7. What is NOT done

* **Both YOLO detectors trained and evaluated; CNN not trained.** The damage detector
  completed 100 epochs on Colab (resumed across T4 GPU and CPU sessions) and its
  checkpoint is `models/damage_detection/yolo11n_cardd.pt`. The part detector completed
  100 epochs and its checkpoint is `models/part_detection/yolo11n_parts.pt`.
* **Both detector test metrics measured.**
  `reports/results/detection_cardd_test.json` contains the CarDD test metrics
  (mAP50 0.7091, mAP50-95 0.5585, Tesla T4) and
  `reports/results/detection_car_parts_test.json` contains the Car Parts test metrics
  (mAP50 0.8882, mAP50-95 0.6548, Tesla T4). Validation metrics are in the matching
  `*_val.json` files. Only the CNN is still marked "not measured" in
  `reports/results/cnn_results.md`.
* **No severity model or labels.**
* **No demo app / integration pipeline** (owned by the shared integration work).
* **No text or tabular model** (other students).

---

## 8. Current status

| Phase | Status |
|---|---|
| 1 Project setup | COMPLETED |
| 2 Dataset exploration | COMPLETED on real data |
| 3 Data preparation | COMPLETED (YOLO datasets built + validated) |
| 4 Model implementation | BOTH YOLO DETECTORS TRAINED (100 epochs each); CNN pending |
| 5 Evaluation | PARTIAL (both detector test + val metrics measured; CNN pending) |
| 6 Inference interface | IMPLEMENTED; works once weights exist |

---

## 9. Next steps

1. **Train on Colab/Kaggle GPU.** Copy the Drive folders into local `/content` (or
   Kaggle `/kaggle/working`), recreate symlinks to the local datasets, and run
   `scripts/prepare_image_data.py` **without** `--copy`. Then train:
   * YOLO11n damage detector on `data/processed/images/cardd/data.yaml`;
   * YOLO11n part detector on `data/processed/images/car_parts/data.yaml`;
   * ResNet-18 CNN baseline on CarDD.
2. **Copy weights back.** Ultralytics saves runs under
   `runs/detect/<project>/<name>/weights/`; copy `best.pt` from there into:
   * `models/damage_detection/yolo11n_cardd.pt`
   * `models/part_detection/yolo11n_parts.pt`
   * `models/cnn/cardd_cnn.pt`
3. **Evaluate on the test split** and write the measured JSON/Markdown into
   `reports/results/`. Fill `reports/results/cnn_results.md` with real numbers only,
   stating split, checkpoint, threshold and hardware.
4. **Smoke-test inference** with a real photo:
   ```python
   from src.inference.predict import analyze_image
   print(analyze_image("path/to/car.jpg"))
   ```
   Verify the schema, bbox coordinates and confidence values.
5. **Optional:** human-label a small severity subset using
   `src/severity/severity_labels.py` before attempting a severity model. Do not guess.
6. **Integration:** expose `analyze_image()` output to
   `src/integration/feature_fusion.py` once the other models exist.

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
3. Do not retrain locally; do not fabricate metrics; do not claim severity support.
4. Keep `README.md` updated whenever behaviour, paths or status change.
5. Preserve `src/text_model/` and `src/fraud_model/` (other owners).
6. Continue from the first unfinished item in section 9.
