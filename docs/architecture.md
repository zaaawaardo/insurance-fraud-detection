# Architecture — Vehicle Image Module

_Owner: Mohamed Abdelhak. Last updated: 2026-11-13._

This document describes the image component only. The text model
(`src/text_model/`) and the tabular fraud model (`src/fraud_model/`) are owned by
the other team members and are **not** described as implemented here.

---

## 1. Where the image module fits

The full project combines three signals:

```text
vehicle photo ──► image module ──► damage detections (part, damage_type, severity, bbox, confidence)
claim text    ──► text model   ──► text risk signal
claim table   ──► fraud model  ──► tabular fraud probability
                          │
                          ▼
             src/integration/feature_fusion.py
                          │
                          ▼
                 final fraud decision
```

The image module produces a **structured, JSON-compatible result** that the
integration layer can consume. It does not decide fraud itself.

Public entry point:

```python
from src.inference.predict import analyze_image

result = analyze_image("path/to/car.jpg")
```

Result contract:

```json
{
  "image": "car.jpg",
  "source": "yolo11n | cnn_classifier",
  "n_detections": 2,
  "detections": [
    {
      "part": "Front-door",
      "damage_type": "dent",
      "severity": "unknown",
      "confidence": 0.83,
      "bbox": [120.0, 240.0, 410.0, 520.0]
    }
  ],
  "notes": ["severity is 'unknown': no severity labels exist in the datasets"]
}
```

Unknown values are **never guessed**: `part` and `bbox` may be `null`, and
`severity` is `"unknown"` until labelled data and a trained model exist.

---

## 2. Module layout

```text
src/
├── config.py                     # paths, classes, seed, checkpoints, thresholds
├── data/
│   ├── load_data.py              # unified dataset loading (README entry point)
│   ├── preprocess_images.py      # Pillow load/resize/letterbox (CPU-only)
│   ├── annotation_reader.py      # COCO / Supervisely / LabelMe / VOC / CVAT / YOLO readers
│   ├── dataset_inspector.py      # real-data inspection + reports
│   ├── annotation_converter.py   # annotations → YOLO dataset
│   └── dataset_splitter.py       # seed 42, 70/15/15, leakage control
├── preprocessing/
│   ├── image_preprocessing.py    # tensor conversion / ImageNet normalisation (torch optional)
│   └── augmentation.py           # train-time augmentation
├── image_model/                  # CNN baseline (root README requirement)
│   ├── dataset.py                # CarDD multi-label dataset
│   ├── model.py                  # ResNet-18 / small CNN
│   ├── train.py                  # Colab/Kaggle training loop
│   ├── evaluate.py               # measured metrics only
│   └── predict.py                # classification-only prediction
├── detection/
│   ├── damage_detector.py        # YOLO11n wrapper (damage)
│   ├── part_detector.py          # YOLO11n wrapper (parts)
│   └── associate.py              # damage → part association by containment
├── severity/
│   ├── severity_labels.py        # label contract + proposed protocol
│   └── severity_classifier.py    # explicit "unavailable" implementation
├── evaluation/
│   ├── classification_metrics.py # NumPy multi-label metrics
│   ├── detection_metrics.py      # IoU matching, AP, mAP@0.5 / 0.75
│   └── visualize_results.py      # box drawing + PR curves
└── inference/
    ├── output_formatter.py       # normalises to the public schema
    └── predict.py                # analyze_image()
```

---

## 3. Data flow

### 3.1 Exploration (CPU, no model)

```text
raw dataset root
   │
   ├─ index_images()              # image files only; mask folders excluded
   └─ discover_annotation_sets()  # detects format, normalises to Ann/AnnotationSet
            │
            ▼
   dataset_inspector.inspect_dataset()
            │
            ├─ image quality (corrupt, exact/near duplicates, sizes)
            ├─ per-class counts, imbalance, bbox statistics
            ├─ role inference (part vs damage, from class names)
            ├─ severity scan (class names, extra fields, tags)
            ├─ part/damage pairing scan
            └─ documented-vs-measured comparison
            │
            ▼
   reports/results/metrics/<dataset>_inspection.{json,md}
```

### 3.2 Preparation

```text
COCO JSON (CarDD) ───────────────┐
Supervisely JSON (parts/damages) ┤
                                 ▼
                    annotation_converter
                       │  bbox → YOLO cx cy w h
                       │  official split for CarDD
                       │  shared 70/15/15 split for paired images
                       ▼
        data/processed/images/{cardd,car_parts,car_damages_extra}
                       │
                       ├─ data.yaml
                       ├─ manifest.json
                       └─ {train,val,test}/{images,labels}
```

### 3.3 Training (Google Colab / Kaggle GPU only)

```text
data/processed/images/cardd/data.yaml ──► YOLO11n damage detector
data/processed/images/car_parts/data.yaml ──► YOLO11n part detector
CarDD COCO ──► ResNet-18 multi-label CNN baseline
                       │
                       ▼
        models/{damage_detection,part_detection,cnn}/*.pt
```

No training is run on the local laptop: it has no NVIDIA GPU. See
`notebooks/04_image_training_colab.ipynb`.

### 3.4 Inference

```text
image file
   │
   ├─ YOLO damage weights available?
   │     yes ──► DamageDetector.detect()
   │              │
   │              ├─ part weights available? ──► PartDetector.detect() ──► associate
   │              ▼
   │           raw detections
   │
   ├─ no YOLO, but CNN checkpoint available?
   │     yes ──► CNN classification (no bbox, no part)
   │
   └─ neither ──► ModelsUnavailableError (clear message, no fake output)
   │
   ▼
output_formatter.build_result()
   │  clamp/validate bbox, validate severity, round confidence, sort
   ▼
public JSON result
```

---

## 4. Model choices

| Component | Model | Why |
|---|---|---|
| Damage detection | **YOLO11n** (`ultralytics`) | Primary pipeline: real-time, gives bbox + class + confidence, small enough to train on a free Colab GPU |
| Part detection | **YOLO11n** | Same toolchain, small 998-image dataset |
| Damage → part | Overlap heuristic (containment) | No joint part+damage labels; transparent and reports an overlap score |
| CNN baseline | **ResNet-18** multi-label | Required by the root README; compares classification against detection |
| Severity | Not trained | No severity labels exist in either dataset |

Details of the CNN baseline are in `docs/cnn_documentation.md`.

---

## 5. Design decisions

1. **Detection first, classification as baseline.** The requirement is "which part,
   which damage, where". Detection answers all three; a plain CNN cannot localise.
2. **Format detection instead of hard-coded parsers.** The reader identifies COCO,
   Supervisely, LabelMe, Pascal VOC, CVAT and YOLO files, so an unexpected dataset
   layout does not silently produce zeros.
3. **Roles from class names, not folder names.** The part/damage folder names are
   inverted; the inspection report explicitly warns about the mismatch.
4. **Leakage-safe splits.** Exact duplicate and paired images are grouped by canonical
   file name so the same photo never appears in two splits.
5. **Never fabricate results.** No weights → explicit error. No severity labels →
   `"unknown"`. No training run → no metrics in the reports.
6. **CPU-first tooling.** Data inspection and tests need only NumPy, Pillow,
   matplotlib, pandas, PyYAML and pytest. Torch/Ultralytics are optional and only
   required for training or inference with weights.
7. **Symlinks for processed images.** Avoids duplicating ~9 GB; `--copy` is available
   when a portable tree is needed (e.g. uploading to Colab).

---

## 6. Evaluation protocol

* **Detectors:** per-class precision, recall, AP@0.5, mAP@0.5 and mAP@0.75,
  computed from the test split by `src/evaluation/detection_metrics.py` (or by
  Ultralytics `model.val`).
* **CNN baseline:** per-class precision/recall/F1, macro-F1, exact-match accuracy,
  threshold chosen on validation only.
* **Severity:** not evaluated — no ground truth.
* **Inference time:** measured on the machine that runs the demo; hardware must be
  stated with the number.

Metrics are recorded only after a real run, in `reports/results/cnn_results.md`
and the JSON files produced by the training notebook.

---

## 7. Integration contract

The integration layer may rely on:

* `analyze_image(path)` returning the schema above;
* `detections` sorted by descending confidence;
* `bbox` in original-image pixel coordinates `[x1, y1, x2, y2]`, or `null`;
* `severity` always one of `"minor" | "moderate" | "severe" | "unknown"`
  (currently always `"unknown"`);
* explicit exceptions (`ModelsUnavailableError`, `DetectorUnavailableError`,
  `SeverityUnavailableError`, `FileNotFoundError`) instead of placeholder results.

It must **not** assume that `part` is present, that severity is available, or that a
model was trained on the local machine.

---

## 8. Known limitations

* Part association is geometric, not learned; overlapping parts can be ambiguous.
* The extra damage package uses different class names from CarDD, so the two damage
  datasets are kept separate rather than merged.
* Two degenerate line-shaped polygons are skipped when writing YOLO labels.
* No severity labels, no vehicle identity, no repair-cost labels.
* CNN baseline cannot localise damage and is only a fallback/benchmark.
* Real metrics are unavailable until the Colab/Kaggle notebook is run.
