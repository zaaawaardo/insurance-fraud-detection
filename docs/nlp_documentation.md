# Text module

## Purpose
Reads the raw claim `Description` and produces `p_text_fraud` (0-1). The Random Forest uses it as one feature next to the tabular and image features.

Pipeline: `Description -> clean_text -> TF-IDF (1-2 grams) -> Multinomial NB -> p_text_fraud`

## Data
| | |
|---|---|
| Inputs | `data/raw/text_reports/train_claims.csv`, `test_claims.csv` |
| Columns | `Description`, `FraudLabel` (0/1, Yes/No, Fraud/Legitimate) |
| Labelled output | `data/processed/text/claims_clean.csv` (`row_id, ClaimID, Description, FraudLabel, text, split`) |
| Unlabeled output | `data/processed/text/claims_unlabeled.csv`, scored into `text_scores_unlabeled.csv` |

Processing: labels mapped to 0/1; rows without text or label dropped; text lowercased; URLs, emails and HTML removed; numbers replaced by `num`; punctuation removed; negations kept; texts under 5 words, conflicting labels and exact duplicates removed; stratified 80/20 split stored in `split`. A source file with one FraudLabel value for all rows is kept as unlabeled.

## Model
TF-IDF (`min_df=3`, `max_df=0.9`, sublinear TF, negations kept) + Multinomial NB. `alpha` and the n-gram range selected by 5-fold PR-AUC on training rows. Threshold from out-of-fold training predictions at 80% fraud recall. Final pipeline refit on all labelled rows.

## Artifacts
| Path | Content |
|---|---|
| `models/nlp/nb_text.joblib` | final pipeline |
| `models/nlp/nb_text_metadata.json` | parameters, threshold, test metrics |
| `data/processed/text/text_oof_scores.csv` | out-of-fold `p_text_fraud` per labelled claim (`row_id`, `ClaimID`) |
| `reports/results/nlp_results.md` | results table and curves |
| `reports/figures/nlp/*.png` | figures |

## Interface
```python
from src.text_model.predict import score_report, score_reports, predict_report
```

`score_report(raw_text)` returns a float, `score_reports(list)` a list of floats, `predict_report(raw_text)` returns `p_text_fraud`, `label`, `threshold`, `fraud_words`, `legit_words`. Cleaning is internal. For Random Forest training use `text_oof_scores.csv` joined on `ClaimID`; the saved model is fitted on all rows and its in-sample scores leak.

## Results
Test set: 131 rows, fraud rate 10.69%. ROC-AUC 0.4451, PR-AUC 0.1011 (random baseline 0.1069). The descriptions are template summaries of the structured fields and carry no fraud wording, so the text does not separate the classes on this dataset.
