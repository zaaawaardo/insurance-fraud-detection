# Text model

This part of the project scores the free-text `Description` of a claim and returns `p_text_fraud`, a number between 0 and 1. It is only a triage signal. The text, tabular and image datasets come from different sources and do not share claim IDs, so this score is not used as an input to the other models.

The pipeline is:

```text
description -> clean_text -> TF-IDF (1-2 grams) -> Multinomial Naive Bayes -> p_text_fraud
```

## Setup

Run the commands from the repository root:

```bash
pip install -r requirements.txt
pip install "scikit-learn>=1.4" joblib
```

`scikit-learn` and `joblib` are commented out in `requirements.txt`, so the text module needs them installed separately. If you want the FastAPI example, install `fastapi` and `uvicorn` as well.

## Training

### 1. Add the data

Put the two CSV files in `data/raw/text_reports/`:

| File | Required columns | Optional |
|---|---|---|
| `train_claims.csv` | `Description`, `FraudLabel` | `ClaimID` |
| `test_claims.csv` | `Description`, `FraudLabel` | `ClaimID` |

`FraudLabel` can be `1/0`, `Yes/No`, `Fraud/Legitimate` or `true/false`. Any other value raises an error. If a file has only one label value across more than 50 rows, it is treated as unlabeled and scored after training.

### 2. Clean and split

```bash
python -m src.data.preprocess_text
```

The options are `--train`, `--test`, `--out`, `--min-words` (default 5) and `--use-test-labels`.

This writes:

- `data/processed/text/claims_clean.csv` with `row_id, ClaimID, Description, FraudLabel, text, split`
- `data/processed/text/claims_unlabeled.csv` for unlabeled rows

It drops descriptions under five words, rows with conflicting labels, and exact duplicates. The stratified 80/20 split is stored in the `split` column.

### 3. Train

```bash
python -m src.text_model.train
```

The main options are:

- `--data` for a different processed CSV
- `--threshold-policy` with `max-flag-rate`, `f1` or `recall`
- `--max-flag-rate` for the alert-budget policy (default 0.25)
- `--target-recall` for the old recall policy (default 0.80)
- `--no-figures` to skip the plots

`alpha` and the n-gram range are tuned with 5-fold PR-AUC on the training rows. The threshold is then picked from out-of-fold training predictions, so the test set is not used to choose it.

The default policy is `max-flag-rate` with a 25% budget. In practice, that means the model flags the highest-scoring 25% of training claims and uses that score as the cutoff. The `f1` policy picks the threshold with the best fraud F1, and `recall` keeps the old minimum-recall rule.

After the threshold is fixed, the script evaluates on the test split and refits the final model on all labelled rows.

It writes:

| Path | Content |
|---|---|
| `models/nlp/nb_text.joblib` | final pipeline |
| `models/nlp/nb_text_metadata.json` | parameters, threshold and test metrics |
| `reports/results/nb_metrics.json` | metrics and reliability values |
| `reports/results/nb_test_predictions.csv` | `row_id, ClaimID, y_true, p_fraud` |
| `data/processed/text/text_oof_scores.csv` | out-of-fold score for each labelled claim |
| `data/processed/text/text_scores_unlabeled.csv` | scores for unlabeled claims |
| `reports/figures/nlp/*.png` | plots |

### 4. Rebuild the report

```bash
python -m src.text_model.compare
```

This writes `reports/results/nlp_results.md` and `reports/figures/nlp/comparison_pr_roc.png`. If `reports/results/transformer_test_predictions.csv` exists, DistilBERT is included in the comparison.

## Scoring a claim

From the command line:

```bash
python -m src.text_model.predict "Rear-ended at a red light, police report filed, photos taken"
```

From Python:

```python
from src.text_model.predict import (
    load_model, score_report, score_reports, explain_report, predict_report,
)

score_report("Rear-ended at a red light, police report filed")   # float
score_reports(["claim one", "claim two"])                       # list[float]
explain_report("text", n=5)                                     # fraud_words / legit_words
predict_report("text")                                          # full result
```

`predict_report` returns something like this:

```json
{
  "p_text_fraud": 0.0753,
  "label": "OK",
  "threshold": 0.1096,
  "fraud_words": [],
  "legit_words": [["accident", -0.311], ["reported", -0.046], ["no", -0.033]]
}
```

Pass the raw description. `clean_text` is applied inside `predict.py`, and the model is cached after the first load. You can pass custom `model_path` and `meta_path` values to any of these functions.

`text_oof_scores.csv` only covers the text dataset. It cannot be joined to the Random Forest data because the claims are different. Also, don't use `predict_report` on training rows: the saved model was refitted on all rows, so those scores leak.

## Small API example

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

Then open `http://localhost:8000/docs`.

## Notebooks

`notebooks/02a_text_data_processing.ipynb` and `notebooks/02b_text_train_save_model.ipynb` walk through the same steps. Run them from the `notebooks/` directory because they use `../data/...` paths.

## Tests

```bash
python -m pytest tests/test_text_model.py -q
```

## Results

The test split has 131 claims and 14 frauds (10.7%). The model does not rank fraud well: ROC-AUC is 0.4451 and PR-AUC is 0.1011, against a no-skill baseline of 0.1069. That is slightly worse than chance, not better.

At the old 0.0273 threshold the model found 12 of 14 frauds, but it also flagged 116 of the 131 claims. That is not a useful review queue. The new 0.1096 threshold flags 27 claims (20.6%) and finds 3 of 14 frauds. Precision is 0.111, recall is 0.214 and F1 is 0.146. The queue is smaller and more realistic, but it still misses most of the fraud.

We also tried DistilBERT on the same split. It gets PR-AUC 0.1691 and ROC-AUC 0.4603, but the difference is not reliable. The permutation p-value is 0.1963, the 95% bootstrap interval for PR-AUC is 0.0863 to 0.4000, and ROC-AUC is still below 0.5. With only 14 frauds in the test set, that is noise rather than an improvement.

Repeated cross-validation on all 652 labelled rows gives the same picture. PR-AUC is 0.0951 +/- 0.0088 for the current Naive Bayes setup, 0.1082 +/- 0.0117 when digits are kept, and 0.1095 +/- 0.0105 for keep-digits plus Logistic Regression. Shuffled labels average 0.1129 and reach 0.1403 at the 95th percentile, so none of those variants is clearly better than random. Amount buckets and `char_wb` features did not help either.

The descriptions are mostly template summaries of structured fields. There is very little fraud language for the model to learn, which is why the text score stays near chance. Treat `p_text_fraud` as one hint for manual review, not as an automatic decision.

The text CSVs, trained model and figures are tracked in this repository. If you replace the source data, rerun the cleaning, training and report steps so the model, threshold and numbers stay in sync.
