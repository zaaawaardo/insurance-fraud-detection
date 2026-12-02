# Text model results: Naive Bayes and DistilBERT

The text model was evaluated on 3 claims, 1 of which are fraud (33.3%). That is a small positive class, so the ranking metrics are noisy and small differences between models should not be trusted.

The final Naive Bayes model was trained on 100% of the labelled claims (all rows in the cleaned dataset), so the reported test numbers come from the held-out split used for evaluation while the threshold was chosen from training out-of-fold predictions.

## Model comparison

The Naive Bayes baseline uses TF-IDF with 1-2 grams on the cleaned descriptions. DistilBERT is `distilbert-base-uncased`, fine-tuned on the raw text with a class-weighted loss.

| Model | PR-AUC | ROC-AUC | Precision @ 80% recall | Train time (s) |
|---|---|---|---|---|
| Naive Bayes | 0.3333 | 0.0 | 0.3333 | 23.2 |
| DistilBERT | 0.3333 | 0.0 | 0.3333 | 952.7 |

![Precision-recall and ROC curves](../figures/nlp/comparison_pr_roc.png)

## Is the difference real?

The permutation test shuffles the labels, and the interval is a stratified bootstrap of the test set. With only 14 frauds, neither number is stable enough to support a close comparison.

| Model | PR-AUC 95% CI | Permutation p | Null PR-AUC 95th |
|---|---|---|---|
| DistilBERT | 0.0863-0.4000 | 0.1963 | 0.224 |

Neither model is reliably better than chance. DistilBERT's higher PR-AUC is inside the noise.

## Threshold

The deployed cutoff is 0.1093. It was selected using a 25% alert budget on training out-of-fold predictions, so the test set was not used to choose it.

| Data | TP | FP | FN | TN | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|---|---|---|---|
| Training OOF | 14 | 146 | 54 | 424 | 0.0875 | 0.2059 | 0.1228 | 0.2508 |
| Test | 12 | 25 | 7 | 100 | 0.3243 | 0.6316 | 0.4286 | 0.2569 |

On the test set this flags 25.7% of claims and catches 63.2% of the frauds. The OOF row is shown because that is what the threshold was fitted on; the test row is the one that matters for claims the model has not seen.

This is a review-capacity setting, not evidence that the model can decide claims. The queue is smaller, but the model still misses most frauds.

## Words the model relies on

These are the strongest log-probability differences for Naive Bayes. They show what the model learned from this dataset, not what causes fraud.

Fraud side: `concerns regarding`, `regarding`, `involved unfortunately`, `scene assist`, `incident emergency`, `safety involved`, `bender accident`, `safety`, `drivers unharmed`, `assist`.

Legitimate side: `bender vehicles`, `vehicles damages`, `parties involved`, `reported vehicle`, `vehicles no`, `vehicles thankfully`, `collision involved`, `claim concerns`, `loss valued`, `resulting significant`.
