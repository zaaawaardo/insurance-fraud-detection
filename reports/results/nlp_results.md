# Text model results: Naive Bayes and DistilBERT

The text model was evaluated on 131 claims, 14 of which are fraud (10.7%). That is a small positive class, so the ranking metrics are noisy and small differences between models should not be trusted.

## Model comparison

The Naive Bayes baseline uses TF-IDF with 1-2 grams on the cleaned descriptions. DistilBERT is `distilbert-base-uncased`, fine-tuned on the raw text with a class-weighted loss.

| Model | PR-AUC | ROC-AUC | Precision @ 80% recall | Train time (s) |
|---|---|---|---|---|
| Naive Bayes | 0.1011 | 0.4451 | 0.1091 | 8.0 |
| DistilBERT | 0.1691 | 0.4603 | 0.1094 | 952.7 |

![Precision-recall and ROC curves](../figures/nlp/comparison_pr_roc.png)

## Is the difference real?

The permutation test shuffles the labels, and the interval is a stratified bootstrap of the test set. With only 14 frauds, neither number is stable enough to support a close comparison.

| Model | PR-AUC 95% CI | Permutation p | Null PR-AUC 95th |
|---|---|---|---|
| Naive Bayes | 0.0819-0.1760 | 0.8115 | 0.223 |
| DistilBERT | 0.0863-0.4000 | 0.1963 | 0.224 |

Neither model is reliably better than chance. DistilBERT's higher PR-AUC is inside the noise.

## Threshold

The deployed cutoff is 0.1096. It was selected using a 25% alert budget on training out-of-fold predictions, so the test set was not used to choose it.

| Data | TP | FP | FN | TN | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|---|---|---|---|
| Training OOF | 16 | 115 | 40 | 350 | 0.1221 | 0.2857 | 0.1711 | 0.2514 |
| Test | 3 | 24 | 11 | 93 | 0.1111 | 0.2143 | 0.1463 | 0.2061 |

On the test set this flags 20.6% of claims and catches 21.4% of the frauds. The OOF row is shown because that is what the threshold was fitted on; the test row is the one that matters for claims the model has not seen.

This is a review-capacity setting, not evidence that the model can decide claims. The queue is smaller, but the model still misses most frauds.

## Words the model relies on

These are the strongest log-probability differences for Naive Bayes. They show what the model learned from this dataset, not what causes fraud.

Fraud side: `involved unfortunately`, `safety`, `bender accident`, `collision caused`, `potential`, `assessed num`, `underscoring importance`, `damage vehicle`, `occurred incident`, `following`.

Legitimate side: `parties involved`, `vehicles damages`, `bender vehicles`, `reported vehicle`, `vehicles thankfully`, `reported result`, `loss valued`, `vehicles no`, `reported parties`, `collision involved`.
