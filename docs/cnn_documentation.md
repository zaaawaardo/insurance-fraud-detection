# CNN Baseline — Multi-Label Car Damage Classification

_Owner: Mohamed Abdelhak. Last updated: 2026-11-24._

This document explains the CNN part of the image module. The **primary** pipeline is
YOLO11n object detection (`src/detection/`); the CNN is the baseline required by the
root README and a fallback when only a classification checkpoint exists.

> **Status: trained and evaluated on a Tesla T4 in Colab.** The best checkpoint is
> restored at `models/cnn/cardd_cnn.pt`; measured test metrics are in
> `reports/results/cnn_eval_test.json` and `reports/results/cnn_results.md`.
> Training/evaluation runs on Google Colab / Kaggle via
> `notebooks/04_image_training_colab.ipynb`. Only measured numbers are recorded.

---

## 1. Problem formulation

CarDD is an **object-detection** dataset: one image can contain several damage
instances of different classes. For a classification baseline this becomes a
**multi-label** problem:

* input: one RGB image;
* output: 6 independent probabilities, one per damage class;
* target: a multi-hot vector, e.g. `[1, 1, 0, 0, 0, 0]` for an image containing a dent
  and a scratch.

Classes (`src/config.py::CARDD_CLASSES`):

```text
dent, scratch, crack, glass shatter, lamp broken, tire flat
```

Multi-label (not multi-class) is the correct choice because damage types co-occur.
A softmax/CrossEntropy formulation would force exactly one label per image.

---

## 2. Files

| File | Responsibility |
|---|---|
| `src/image_model/dataset.py` | Read CarDD COCO, build multi-hot targets, transforms, DataLoaders |
| `src/image_model/model.py` | ResNet-18 (or small CNN) with a 6-output head; save/load checkpoint |
| `src/image_model/train.py` | Training loop, validation, early stopping, checkpointing |
| `src/image_model/evaluate.py` | Test metrics + per-class confusion-matrix figures |
| `src/image_model/predict.py` | Predict damage types for one image |
| `src/evaluation/classification_metrics.py` | NumPy-only multi-label metrics |
| `notebooks/04_image_training_colab.ipynb` | Reproducible GPU recipe |

---

## 3. Dataset pipeline

### 3.1 Indexing

`build_cardd_index(split)` in `src/image_model/dataset.py`:

1. reads `annotations/instances_<split>2017.json` (official CarDD split);
2. maps `category_id → class name`;
3. collects the set of damage classes present in each image;
4. builds a 6-value multi-hot vector;
5. resolves the image path (`<split>2017/<name>`, with a recursive fallback if the
   layout differs).

This function needs **no PyTorch**, so it is unit-tested on a small synthetic COCO
fixture.

### 3.2 Dataset class

`DamageClassificationDataset` is a `torch.utils.data.Dataset` that returns
`(image_tensor, float32 multi-hot target)`.

### 3.3 Transforms

`build_transform(size=224, train=False)`:

* resize to 224×224;
* training only: random horizontal flip, mild colour jitter
  (brightness/contrast 0.15);
* `ToTensor()`;
* ImageNet normalisation: mean `(0.485, 0.456, 0.406)`,
  std `(0.229, 0.224, 0.225)`.

Validation/test use resize + normalise only.

---

## 4. Model

`build_model(backbone="resnet18", num_classes=6, pretrained=False)`

* **ResNet-18** from torchvision; the final fully-connected layer is replaced with
  `nn.Linear(in_features, 6)`.
* `pretrained=True` loads ImageNet weights (downloaded once on Colab/Kaggle).
* A `small` from-scratch CNN is available for quick smoke tests without pretrained
  weights (4 conv blocks → global average pool → dropout → linear).

The model outputs **logits**; sigmoid is applied only at inference/evaluation.

Checkpoint format (`save_checkpoint` → `models/cnn/cardd_cnn.pt`):

```python
{
  "state_dict": model.state_dict(),
  "classes": ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"],
  "meta": {"epoch": ..., "val_macro_f1": ..., "backbone": ..., "size": ...}
}
```

`load_checkpoint` rebuilds the architecture and raises a clear `FileNotFoundError`
if no checkpoint exists.

---

## 5. Training

`src/image_model/train.py`:

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` (multi-label) |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| Scheduler | Cosine annealing |
| Mixed precision | AMP when CUDA is available |
| Batch size | 32 (default) |
| Epochs | 20 (default) with early stopping, patience 5 |
| Input size | 224×224 |
| Seed | 42 |
| Selection metric | validation **macro-F1** at threshold 0.5 |

Each epoch prints train loss, validation loss, validation macro-F1, exact-match
accuracy and duration. The best checkpoint is saved, and the full history is written
to `reports/results/cnn_history.json`. Nothing is pre-filled.

Run on a GPU machine:

```bash
python -m src.image_model.train \
  --epochs 20 --batch-size 32 --workers 2 --backbone resnet18 --pretrained --device cuda
```

### 5.1 Measured run (2026-11-24, Tesla T4)

ImageNet-pretrained ResNet-18, batch 32, AMP, seed 42. Configured for 20 epochs with
early stopping (`patience=5`); the run stopped at epoch 17 and kept the epoch-12
checkpoint (best validation macro-F1 **0.8410**). Total training time was
**1163.83 s (~19.4 min)**. Full per-epoch history is in `reports/results/cnn_history.json`.

---

## 6. Evaluation

`src/image_model/evaluate.py` loads the best checkpoint and evaluates the requested
split (`val` or `test`):

```bash
python -m src.image_model.evaluate --split test \
  --predictions-csv reports/results/cnn_test_predictions.csv
```

It writes `reports/results/cnn_eval_test.json`, an optional per-image CSV with
`image_id`, true/predicted damage types and per-class scores, and, for each class, a
2×2 confusion-matrix figure under `reports/figures/cnn/`. The figures were generated
in Colab; copy that directory separately if the PNGs are needed locally.

Metrics (`src/evaluation/classification_metrics.py`, NumPy only):

* per class: TP, FP, TN, FN, precision, recall, F1, support;
* macro-F1 over the 6 classes;
* exact-match accuracy (all 6 labels correct);
* `best_threshold()` can select a global threshold on validation data
  (`0.1 … 0.7`) by macro-F1, avoiding test-set tuning. The recorded run used the
  default fixed threshold **0.5**; no threshold tuning was performed.

Because classes are imbalanced (scratch 3595 vs tire flat 319 annotations), macro-F1
and per-class recall matter more than plain accuracy.

---

## 7. Inference

`src/image_model/predict.py::predict_image()` returns only classification output:

```json
{
  "image": "car.jpg",
  "source": "cnn_classifier",
  "detections": [{"damage_type": "dent", "confidence": 0.81}],
  "part": null,
  "bbox": null,
  "note": "CNN classification has no localisation; bbox/part are not available."
}
```

`src/inference/predict.py` uses this automatically only when no YOLO weights exist.
The public output formatter then maps it into the standard detection schema with
`bbox: null` and `part: null`.

---

## 8. Why the CNN is not the primary model

| Requirement | Detector (YOLO11n) | CNN baseline |
|---|---|---|
| Damage type | yes | yes |
| Bounding box | yes | **no** |
| Car part | yes (second detector) | **no** |
| Multiple instances | yes | only a set of present classes |

The CNN is still useful: it is simple, fast, and gives a clean multi-label benchmark.
It is also the only option if the team cannot train the detectors in time.

---

## 9. Reproducing on Colab / Kaggle

1. Open `notebooks/04_image_training_colab.ipynb`.
2. Select a GPU runtime.
3. Mount Drive and point `CARDD` / `PARTS` at the raw datasets.
4. Run `scripts/prepare_image_data.py` (no `--copy` when the datasets are symlinked
   into local `/content`).
5. Train the detector(s) and/or the CNN.
6. Evaluate on the test split.
7. Copy the measured JSON/Markdown artefacts back into `reports/results/` (and the
   PNGs into `reports/figures/cnn/`), then update `reports/results/cnn_results.md`
   with the real numbers.

Approximate Colab runtime depends on the free GPU assigned; record the actual
hardware and duration with the results.

---

## 10. Known limitations

* The baseline cannot say **where** the damage is, so it cannot satisfy the full
  requirement on its own.
* Multi-label targets lose instance counts: two dents and one scratch become the same
  vector as one dent and one scratch.
* CarDD images vary in resolution; plain resize can distort thin damage such as
  cracks. Letterboxing is used by the detector path instead.
* Crack is rare (898/8740 CarDD annotations, 48/374 test images) and weak (CNN F1
  0.6452, detector mAP50 0.36). It is a recorded limitation, not fraud evidence; use
  dent, scratch, glass shatter and tire flat for damage-consistency checks.
* Test-set numbers are now recorded from the Colab run.
* All image checkpoints are restored locally but git-ignored; a fresh clone needs the
  Drive artefacts to recreate them.
