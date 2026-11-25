## Team members

| Student | Main responsibility |
|---|---|
| Abdelhak Mohamed | Image processing and CNN |
| Kelanemer  Marouane Khalil | Text processing and NLP |
| Zanaz Ikram | Tabular data and Random Forest |

## Current status (2026-11-24)

| Area | Owner | Status |
|---|---|---|
| Vehicle image data + CNN | Abdelhak Mohamed | Completed on T4/Colab: YOLO damage mAP50 0.7091, part mAP50 0.8882, CNN test macro-F1 0.8171 |
| Text model | Kelanemer Khalil | Naive Bayes trained; ROC-AUC 0.4451, PR-AUC 0.1011 (below random PR baseline 0.1069) |
| Tabular fraud model | Zanaz Ikram | Random Forest trained; fraud precision 0.13 / F1 0.21 (test-reuse caveat in `README_TABULAR.md`) |

All numbers come from measured Colab/Kaggle or notebook output. Training ran on a
GPU, and all three image checkpoints are restored locally under `models/` (CNN,
damage detector, part detector). Weights are git-ignored.

The two image datasets are already present under `data/raw/vehicle_images/` and are
**not** committed to Git. Verified facts, paths and known problems are documented in
[`data/README.md`](data/README.md). Image architecture is in
[`docs/architecture.md`](docs/architecture.md), the CNN baseline in
[`docs/cnn_documentation.md`](docs/cnn_documentation.md), and measured dataset
statistics in [`reports/results/metrics/`](reports/results/metrics/). Implementation
state and next steps are in [`PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md).

this will be the file structer of the full project 

```text
insurance-fraud-detection/
│
├── README.md                         []
├── requirements.txt                  []
├── .gitignore                         []
│
├── data/
│   │
│   ├── raw/
│   │   ├── vehicle_images/            [Abdelhak Mohamed]
│   │   ├── insurance_claims/          [Zanaz Ikram]
│   │   └── text_reports/              [Kel anemer Khalil]
│   │
│   ├── processed/
│   │   ├── images/                    [Abdelhak Mohamed]
│   │   ├── tabular/                   [Zanaz Ikram]
│   │   └── text/                      [Kelanemer Khalil]
│   │
│   └── README.md                      [Abdelhak Mohamed]
│
├── notebooks/
│   ├── 01_image_exploration.ipynb     [Abdelhak Mohamed]
│   ├── 01_image_annotation_analysis.ipynb [Abdelhak Mohamed]
│   ├── 04_image_training_colab.ipynb  [Abdelhak Mohamed]  # GPU training recipe
│   ├── 02_text_exploration.ipynb      [Kelanemer Khalil]
│   └── 03_tabular_exploration.ipynb   [Zanaz Ikram]
│
├── src/
│   │
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py               [Abdelhak Mohamed]
│   │   ├── preprocess_images.py       [Abdelhak Mohamed]
│   │   ├── preprocess_text.py         [Kelanemer Khalil]
│   │   └── preprocess_tabular.py      [Zanaz Ikram]
│   │
│   ├── image_model/                  # STUDENT 1
│   │   ├── __init__.py
│   │   ├── dataset.py                 [Abdelhak Mohamed]
│   │   ├── model.py                   [Abdelhak Mohamed]
│   │   ├── train.py                   [Abdelhak Mohamed]
│   │   ├── predict.py                 [Abdelhak Mohamed]
│   │   └── evaluate.py                [Abdelhak Mohamed]
│   │
│   ├── detection/                    # ADDED - primary image pipeline
│   │   ├── damage_detector.py         [Abdelhak Mohamed]  # YOLO11n damage
│   │   ├── part_detector.py           [Abdelhak Mohamed]  # YOLO11n parts
│   │   └── associate.py               [Abdelhak Mohamed]  # damage -> part
│   │
│   ├── evaluation/                   # ADDED - image metrics
│   │   ├── detection_metrics.py       [Abdelhak Mohamed]
│   │   ├── classification_metrics.py  [Abdelhak Mohamed]
│   │   └── visualize_results.py       [Abdelhak Mohamed]
│   │
│   ├── inference/                    # ADDED - public analyze_image()
│   │   ├── predict.py                 [Abdelhak Mohamed]
│   │   └── output_formatter.py        [Abdelhak Mohamed]
│   │
│   ├── preprocessing/                # ADDED - torch-ready helpers
│   │   ├── image_preprocessing.py     [Abdelhak Mohamed]
│   │   └── augmentation.py            [Abdelhak Mohamed]
│   │
│   ├── text_model/                   # STUDENT 2
│   │   ├── __init__.py
│   │   ├── dataset.py                 [Kelanemer Khalil]
│   │   ├── naive_bayes.py             [Kelanemer Khalil]
│   │   ├── transformer.py             [Kelanemer Khalil]
│   │   ├── train.py                   [Kelanemer Khalil]
│   │   ├── predict.py                 [Kelanemer Khalil]
│   │   └── evaluate.py                [Kelanemer Khalil]
│   │
│   ├── fraud_model/                  # STUDENT 3
│   │   ├── __init__.py
│   │   ├── feature_engineering.py     [Zanaz Ikram]
│   │   ├── random_forest.py           [Zanaz Ikram]
│   │   ├── train.py                   [Zanaz Ikram]
│   │   └── evaluate.py                [Zanaz Ikram]
│   │
│   ├── integration/                  # SHARED
│   │   ├── __init__.py
│   │   ├── feature_fusion.py          
│   │
│   └── utils/                        # SHARED
│       ├── __init__.py
│       ├── metrics.py                 []
│       └── visualization.py           []
│
├── models/
│   ├── cnn/                           [Abdelhak Mohamed]
│   ├── nlp/                           [Kelanemer Khalil]
│   └── random_forest/                 [Zanaz Ikram]
│
├── reports/
│   ├── figures/
│   │   ├── cnn/                       [Abdelhak Mohamed]
│   │   ├── nlp/                       [Kelanemer Khalil]
│   │   └── random_forest/             [Zanaz Ikram]
│   │
│   ├── results/
│   │   ├── cnn_results.md             [Abdelhak Mohamed]
│   │   ├── nlp_results.md             [Kelanemer Khalil]
│   │   └── rf_results.md              [Zanaz Ikram]
│   │
│   └── final_report.pdf               [ALL THREE]
│
├── tests/
│   ├── test_image_model.py            [Abdelhak Mohamed]
│   ├── test_text_model.py             [Kelanemer Khalil]
│   ├── test_fraud_model.py            [Zanaz Ikram]
│   └── test_prediction_pipeline.py    [Abdelhak Mohamed]
│
├── scripts/                          # SHARED
│   ├── train_all.py                   
│   ├── predict_claim.py               
│   ├── check_environment.py            [Abdelhak Mohamed]
│   ├── inspect_dataset.py              [Abdelhak Mohamed]
│   └── prepare_image_data.py           [Abdelhak Mohamed]
│
├── demo/                              # SHARED
│   └── app.py                         []
│
└── docs/
    ├── architecture.md                [Abdelhak Mohamed]
    ├── cnn_documentation.md           [Abdelhak Mohamed]
    ├── nlp_documentation.md           [Kelanemer Khalil]
    └── rf_documentation.md            [Zanaz Ikram]

```
## Responsibilities
you’ll find the most important project files and a description of what each student is expected to do in them 

### 1. Abdelhak Mohamed — Image model (CNN)

**Main files**
- `notebooks/01_image_exploration.ipynb` — explore and visualize the image dataset.
- `src/data/load_data.py` — load the project datasets.
- `src/data/preprocess_images.py` — resize, normalize, and prepare images.
- `src/image_model/dataset.py` — create the PyTorch dataset and data loaders.
- `src/image_model/model.py` — define the CNN.
- `src/image_model/train.py` — train the CNN.
- `src/image_model/predict.py` — predict from a vehicle image.
- `src/image_model/evaluate.py` — evaluate the model.
- `models/cnn/` — save the trained model.
- `reports/results/cnn_results.md` — record CNN results.
- `docs/cnn_documentation.md` — explain the CNN implementation.

**Also shared**
- `src/integration/` — combine model outputs.
- `src/utils/` — shared metrics and visualizations.
- `scripts/` and `demo/` — connect and demonstrate the complete system.

**Implementation status (2026-11-24)**
- **Datasets verified on real files** (not synthetic): CarDD 4000 images / 8740
  annotations; part/damage packages 1812 images / 24 851 polygons with 441 paired
  images. Full details: [`data/README.md`](data/README.md).
- **Implemented and unit-tested:** annotation readers, dataset inspector, YOLO
  conversion, leakage-safe splits, YOLO11n detector/part wrappers, damage→part
  association, CNN baseline (ResNet-18 multi-label), classification/detection metrics,
  output formatter and the public `analyze_image()` interface.
- **Processed YOLO datasets built** in `data/processed/images/` (git-ignored).
- **All image models trained and evaluated on test.** The laptop has no NVIDIA GPU;
  training ran on a Tesla T4 in Colab. Damage detector: mAP50 0.7091 / mAP50-95
  0.5585 on the CarDD test split (`reports/results/detection_cardd_test.json`).
  Part detector: mAP50 0.8882 / mAP50-95 0.6548 on the Car Parts test split
  (`reports/results/detection_car_parts_test.json`). CNN baseline: test macro-F1
  0.8171 and exact-match 0.6337 on 374 images
  (`reports/results/cnn_eval_test.json`). Validation metrics are in the matching
  `*_val.json` files and `reports/results/cnn_history.json`. The reproducible recipe
  is [`notebooks/04_image_training_colab.ipynb`](notebooks/04_image_training_colab.ipynb).
- **Known limitation:** crack is rare (898/8740 CarDD annotations, 48/374 test images)
  and the weakest class (CNN F1 0.6452, detector mAP50 0.36). It is recorded as a
  limitation and excluded from fraud-consistency rules; dent, scratch, glass shatter
  and tire flat are used instead.
- **Weights:** all three image checkpoints are restored locally:
  `models/cnn/cardd_cnn.pt`, `models/damage_detection/yolo11n_cardd.pt` and
  `models/part_detection/yolo11n_parts.pt`. All `*.pt` files are git-ignored, so
  `analyze_image()` works locally without retraining.

Quick start (CPU-only: inspection and tests):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/inspect_dataset.py cardd --samples 6
python scripts/inspect_dataset.py car_parts_and_damages --samples 6
python scripts/prepare_image_data.py          # symlinks; add --copy to duplicate
python -m pytest -q
```

To train on Google Colab / Kaggle, package the transfer archives first (details in
[`data/README.md`](data/README.md#6-moving-the-data-to-google-colab-zip)):

```bash
python scripts/package_datasets.py
# uploads: image_datasets.zip + insurance-fraud-detection-code.zip
```

> On Colab you may see a harmless `ipykernel` / `jupyter-client` dependency warning
> from pip. `jupyterlab` and `ipykernel` are now commented out in `requirements.txt`
> so they do not overwrite Colab's pinned notebook packages.

> Ultralytics writes runs under `runs/detect/<project>/<name>/weights/`. Copy `best.pt`
> from there into `models/...` before calling `analyze_image()`.

Inference after training on Colab/Kaggle:

```python
from src.inference.predict import analyze_image
print(analyze_image("path/to/car.jpg"))
```

### 2. Kelanemer Khalil — Text model (NLP)
check README_TEXT.md for more info

**Main files**
- `notebooks/02_text_exploration.ipynb` — explore the text data.
- `src/data/preprocess_text.py` — clean and prepare text.
- `src/text_model/dataset.py` — prepare text for training.
- `src/text_model/naive_bayes.py` — implement Naive Bayes.
- `src/text_model/transformer.py` — implement the Transformer model.
- `src/text_model/train.py` — train the models.
- `src/text_model/predict.py` — analyze a claim report.
- `src/text_model/evaluate.py` — evaluate both models.
- `models/nlp/` — save trained models.
- `reports/results/nlp_results.md` — record NLP results.
- `docs/nlp_documentation.md` — explain the NLP implementation.

### 3. Zanaz Ikram — Tabular model (Random Forest)

**Main files**
- `notebooks/03_tabular_exploration.ipynb` — explore the claims dataset.
- `src/data/preprocess_tabular.py` — clean and prepare tabular data.
- `src/fraud_model/feature_engineering.py` — create useful features.
- `src/fraud_model/random_forest.py` — implement Random Forest.
- `src/fraud_model/train.py` — train the model.
- `src/fraud_model/evaluate.py` — evaluate the model.
- `models/random_forest/` — save the trained model.
- `reports/results/rf_results.md` — record Random Forest results.
- `docs/rf_documentation.md` — explain the implementation.

## Important shared files

- `README.md` — project overview and instructions.
- `requirements.txt` — Python dependencies.
- `.gitignore` — files Git should ignore.
- `src/integration/feature_fusion.py` — combine outputs from the image, text, and tabular models.
- `src/integration/prediction_pipeline.py` — run the complete prediction process.
- `reports/final_report.pdf` — final project report.

## Important dataset check

Before implementing the models, verify that:
- The image dataset contains labels suitable for the image task.
- The text dataset actually contains claim descriptions or reports.
- The tabular dataset contains a valid fraud target column.
- Do not claim capabilities that the datasets do not support.
