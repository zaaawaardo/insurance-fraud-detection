# Text module

The text module reads the raw claim `Description` and returns `p_text_fraud`, a score between 0 and 1. It is an independent triage signal. The text claims share no identifier with the tabular or image data, so the score is not used as a feature in those models.

The pipeline is:

```text
Description -> clean_text -> TF-IDF (1-2 grams) -> Multinomial NB -> p_text_fraud
```

## Data

The inputs are `data/raw/text_reports/train_claims.csv` and `test_claims.csv`. Both need a `Description` and a `FraudLabel` column. `ClaimID` is optional. Labels can be written as `0/1`, `Yes/No`, `Fraud/Legitimate` or `true/false`.

Preprocessing maps the labels to 0 and 1, drops rows without text or a label, lowercases the text, removes URLs, emails and HTML, replaces numbers with `num`, removes punctuation and keeps negations. Descriptions under five words, rows with conflicting labels and exact duplicates are removed. The remaining rows get a stratified 80/20 split, stored in the `split` column.

The cleaned data goes to `data/processed/text/claims_clean.csv` with `row_id, ClaimID, Description, FraudLabel, text, split`. Rows from a source file that has only one label value are kept separately in `claims_unlabeled.csv` and scored after training.

## Model and threshold

The model is TF-IDF with `min_df=3`, `max_df=0.9`, sublinear term frequency and negations kept, followed by Multinomial Naive Bayes. `alpha` and the n-gram range are chosen by 5-fold PR-AUC on the training rows.

The decision threshold is picked from out-of-fold predictions on the training split. The default policy is `max-flag-rate` with a 25% budget: take the highest-scoring quarter of training claims and use that score as the cutoff. The other options are `f1`, which maximises fraud F1 on the same predictions, and `recall`, which keeps the older minimum-recall rule.

After the threshold is fixed, the model is evaluated on the test split and then refit on all labelled rows. The saved model is the refitted one, so scores on training rows are in-sample and should not be used as evaluation results.

## Files

| Path | Content |
|---|---|
| `models/nlp/nb_text.joblib` | final pipeline |
| `models/nlp/nb_text_metadata.json` | parameters, threshold, policy and metrics |
| `data/processed/text/text_oof_scores.csv` | out-of-fold score for each labelled claim |
| `data/processed/text/text_scores_unlabeled.csv` | scores for unlabeled claims |
| `reports/results/nlp_results.md` | results, reliability check and curves |
| `reports/results/transformer_test_predictions.csv` | optional DistilBERT predictions |
| `reports/results/transformer_metrics.json` | optional DistilBERT metrics |
| `reports/figures/nlp/*.png` | figures |

## Interface

```python
from src.text_model.predict import score_report, score_reports, explain_report, predict_report
```

`score_report(text)` returns a float, `score_reports(list)` returns a list of floats, and `predict_report(text)` returns the score, label, threshold and the words that pushed the score up or down. Cleaning happens inside `predict.py`, so pass the original description.

`text_oof_scores.csv` only covers the text claims. It cannot be joined to the tabular dataset because the claims are different.

## Results

The test split has 131 claims and 14 frauds, so the fraud rate is 10.69%. Naive Bayes gets ROC-AUC 0.4451 and PR-AUC 0.1011 against a random baseline of 0.1069. The ranking is slightly worse than chance.

The old threshold was chosen to reach 80% recall on training out-of-fold predictions. It deployed at 0.0273 and flagged 88.6% of the test claims (`TP=12, FP=104, FN=2, TN=13`). The default 25% alert budget deploys at 0.1096 and flags 20.6% of claims (`TP=3, FP=24, FN=11, TN=93`). That gives recall 0.214, precision 0.111 and F1 0.146. The queue is more realistic, but most frauds are still missed.

DistilBERT gets PR-AUC 0.1691 and ROC-AUC 0.4603 on the same split. The difference is not reliable: the permutation p-value is 0.1963, the 95% bootstrap interval for PR-AUC is 0.0863 to 0.4000, and ROC-AUC is still below 0.5. With only 14 frauds in the test set, the higher PR-AUC is within noise.

Repeated 5-fold cross-validation on all 652 labelled rows gives the same result. PR-AUC is 0.0951 +/- 0.0088 for the current Naive Bayes setup, 0.1082 +/- 0.0117 when digits are kept, and 0.1095 +/- 0.0105 for keep-digits plus Logistic Regression. Shuffled labels average 0.1129 and reach 0.1403 at the 95th percentile. Amount buckets and `char_wb` features did not help.

The descriptions are mostly template summaries of the structured fields. There is little fraud wording in the text, which is why the model stays near chance. Use the score as a hint for manual review, not as an automatic decision.
