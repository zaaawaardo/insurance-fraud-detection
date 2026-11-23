# Text module — claim description scoring

Scores the free-text `Description` of a claim and returns `p_text_fraud` (0-1). The score is a feature for the tabular model and a triage signal on its own.

Pipeline: `raw description -> clean_text -> TF-IDF (1-2 grams) -> Multinomial Naive Bayes -> p_text_fraud`

## Install

Run from the repository root:

```bash
pip install -r requirements.txt
pip install "scikit-learn>=1.4" joblib
```

`scikit-learn` and `joblib` are commented out in the shared `requirements.txt`; the text module needs both. For an API, add `fastapi uvicorn`.

## Train from scratch

### 1. Provide the CSV files

Put the source files in `data/raw/text_reports/`:

| File | Required columns | Optional |
|---|---|---|
| `train_claims.csv` | `Description`, `FraudLabel` | `ClaimID` |
| `test_claims.csv` | `Description`, `FraudLabel` | `ClaimID` |

`FraudLabel` accepts `1/0`, `Yes/No`, `Fraud/Legitimate`, `true/false`. Unknown values raise an error. A source file with one label value for more than 50 rows is treated as unlabeled and scored after training.

### 2. Clean and split

```bash
python -m src.data.preprocess_text
```

Options: `--train`, `--test`, `--out`, `--min-words` (default 5), `--use-test-labels`.

Writes:
- `data/processed/text/claims_clean.csv` — `row_id, ClaimID, Description, FraudLabel, text, split`
- `data/processed/text/claims_unlabeled.csv` — unlabeled source rows

Removes rows with fewer than 5 words, conflicting labels, and exact duplicates. The stratified 80/20 split is stored in the `split` column.

### 3. Train

```bash
python -m src.text_model.train
```

Options: `--data` (processed CSV), `--target-recall` (default 0.80), `--no-figures`.

Tunes `alpha` and the n-gram range by 5-fold PR-AUC on training rows, picks the threshold from out-of-fold training predictions, evaluates on the test split, then refits the final model on all labelled rows.

Writes:

| Path | Content |
|---|---|
| `models/nlp/nb_text.joblib` | final pipeline |
| `models/nlp/nb_text_metadata.json` | params, threshold, test metrics |
| `reports/results/nb_metrics.json` | metrics |
| `reports/results/nb_test_predictions.csv` | `row_id, ClaimID, y_true, p_fraud` |
| `data/processed/text/text_oof_scores.csv` | out-of-fold score per labelled claim |
| `data/processed/text/text_scores_unlabeled.csv` | scores for unlabeled claims |
| `reports/figures/nlp/*.png` | plots |

### 4. Build the report

```bash
python -m src.text_model.compare
```

Writes `reports/results/nlp_results.md` and `reports/figures/nlp/comparison_pr_roc.png`. If `reports/results/transformer_test_predictions.csv` exists, it is included in the comparison.

## Score a description

Command line:

```bash
python -m src.text_model.predict "Rear-ended at a red light, police report filed, photos taken"
```

Python:

```python
from src.text_model.predict import (
    load_model, score_report, score_reports, explain_report, predict_report,
)

score_report("Rear-ended at a red light, police report filed")   # float
score_reports(["claim one", "claim two"])                       # list[float]
explain_report("text", n=5)                                     # fraud_words / legit_words
predict_report("text")                                          # full result
```

`predict_report` returns:

```json
{
  "p_text_fraud": 0.0753,
  "label": "SUSPICIOUS",
  "threshold": 0.0273,
  "fraud_words": [],
  "legit_words": [["accident", -0.311], ["reported", -0.046]]
}
```

Pass the **raw** description — `clean_text` is applied inside `predict.py`. The model and metadata are cached on first load. Custom paths can be passed as `model_path` / `meta_path` to any of these functions.

For Random Forest training, join `data/processed/text/text_oof_scores.csv` on `ClaimID`. Do not use `predict_report` on training rows: the saved model was refitted on all rows, so those scores leak.

## Use in an API

```python
from fastapi import FastAPI
from pydantic import BaseModel
from src.text_model.predict import predict_report, score_reports

app = FastAPI()

class Claim(BaseModel):
    description: str

@app.post("/score")
def score(claim: Claim):
    return predict_report(claim.description)

@app.post("/score/batch")
def batch(claims: list[Claim]):
    return {"p_text_fraud": score_reports(c.description for c in claims)}
```

```bash
uvicorn app:app --reload
```

Open `http://localhost:8000/docs` to try it.

## Notebooks

`notebooks/02a_text_data_processing.ipynb` and `notebooks/02b_text_train_save_model.ipynb` show the same pipeline step by step. They use `../data/...` paths, so run them from the `notebooks/` directory.

## Tests

```bash
python -m pytest tests/test_text_model.py -q
```

## Current results and limits

Test set: 131 rows, fraud rate 10.69%. ROC-AUC 0.4451, PR-AUC 0.1011 (random baseline 0.1069). The deployed threshold 0.0273 gives fraud recall 0.857 and precision 0.103, and flags 88.6% of claims. The source descriptions are template summaries of structured fields, so the text carries little fraud signal. Use `p_text_fraud` as a triage hint, not an automatic decision.

The raw CSVs, trained model, and PNG figures are gitignored. On a fresh clone, copy in the two source CSVs and rerun steps 2-3 (or use `git add -f` if you want those artifacts tracked).
