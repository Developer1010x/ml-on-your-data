# Comparison

- Task: classification
- Target: y
- Split: random
- Rows: train 36168, test untouched 9043
- Classes: no 39922, yes 5289
- Positive class: yes

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by average_precision (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model          | average_precision | roc_auc       | brier            | log_loss         | f1            | balanced_accuracy |
|----------------|-------------------|---------------|------------------|------------------|---------------|-------------------|
| boosting_small | 0.620 ± 0.006     | 0.932 ± 0.003 | 0.063 ± 6.10e-04 | 0.202 ± 0.002    | 0.520 ± 0.011 | 0.699 ± 0.006     |
| baseline       | 0.117 ± 5.88e-05  | 0.500 ± 0.000 | 0.103 ± 4.50e-05 | 0.361 ± 1.19e-04 | 0.000 ± 0.000 | 0.500 ± 0.000     |

## Notes

- Task chosen from the target values: classification. Set --task to override.

