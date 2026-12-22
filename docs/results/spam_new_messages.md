# Evaluation

- Task: semi
- Rows: evaluated 1500
- Chosen: supervised_only

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model           | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|-----------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| supervised_only | 0.879 [0.846, 0.914] | 0.966 [0.949, 0.978] | 0.100 [0.092, 0.108]    | 0.358                      | 0.789 [0.740, 0.831] | 0.853             |

