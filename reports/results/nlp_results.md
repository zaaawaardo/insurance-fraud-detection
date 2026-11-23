# Text module results: Naive Bayes

## Setup

- Test set: 131 claim descriptions.
- Fraud rate: 10.7%.
- Naive Bayes: TF-IDF (1-2 grams) + Multinomial NB on cleaned text.

## Comparison

| Model       | PR-AUC | ROC-AUC| Precision @ 80% recall | Train time (s) |
|---          |---     |---     |---                     |--             -|
| Naive Bayes | 0.1011 | 0.4451 |        0.1091          | 11.0           |

![PR and ROC curves](../figures/nlp/comparison_pr_roc.png)

## Naive Bayes at the deployed threshold

Threshold 0.0273:

- Fraud recall: 0.8571
- Fraud precision: 0.1034
- Fraud F1: 0.1846
- Share of claims flagged: 0.8855
- Confusion matrix: TP=12, FP=104, FN=2, TN=13

## Interpretability: top words (Naive Bayes)

Words most associated with fraud: `involved unfortunately`, `safety`, `bender accident`, `collision caused`, `potential`, `assessed num`, `underscoring importance`, `damage vehicle`, `occurred incident`, `following`.

Words most associated with legitimate claims: `parties involved`, `vehicles damages`, `bender vehicles`, `reported vehicle`, `vehicles thankfully`, `reported result`, `loss valued`, `vehicles no`, `reported parties`, `collision involved`.
