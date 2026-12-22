# Evaluation

- Task: semi
- Rows: evaluated 1500
- Chosen: self_training

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model         | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|---------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| self_training | 0.846 [0.804, 0.886] | 0.960 [0.943, 0.972] | 0.107 [0.099, 0.116]    | 0.377                      | 0.763 [0.712, 0.807] | 0.878             |

