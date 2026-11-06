## Team members

| Student | Main responsibility |
|---|---|
| Abdelhak Mohamed | Image processing and CNN |
| Kelanemer Khalil | Text processing and NLP |
| Zanaz Ikram | Tabular data and Random Forest |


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
│   └── predict_claim.py               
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

### 2. Kelanemer Khalil — Text model (NLP)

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
-Do not claim to predict damage severity or analyze claim text unless the datasets contain the required labels or text.
