# Model report

- Task: classification
- Target: churn
- Split: random
- Rows: train 2520, test 630
- Classes: 0 2655, 1 495
- Positive class: 1
- Chosen: boosting_large
- Decision threshold: 0.290

## Verdict

boosting_large beats baseline on held-out average_precision (the 95% interval excludes zero).

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model          | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|----------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| boosting_large | 0.920 [0.870, 0.953] | 0.985 [0.977, 0.991] | 0.036 [0.027, 0.048]    | 0.119                      | 0.853 [0.795, 0.899] | 0.945             |
| baseline       | 0.157 [0.131, 0.186] | 0.500 [0.500, 0.500] | 0.132 [0.114, 0.152]    | 0.435                      | 0.000 [0.000, 0.000] | 0.500             |

## Calibration (sigmoid)

| cross-validated score (lower is better) | before | after |
|-----------------------------------------|--------|-------|
| brier                                   | 0.037  | 0.033 |
| log_loss                                | 0.159  | 0.114 |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by average_precision (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model          | average_precision | roc_auc       | brier            | log_loss      | f1            | balanced_accuracy |
|----------------|-------------------|---------------|------------------|---------------|---------------|-------------------|
| boosting_large | 0.937 ± 0.009     | 0.984 ± 0.002 | 0.037 ± 0.004    | 0.159 ± 0.026 | 0.848 ± 0.018 | 0.903 ± 0.015     |
| boosting_small | 0.924 ± 0.009     | 0.981 ± 0.004 | 0.037 ± 0.002    | 0.125 ± 0.007 | 0.836 ± 0.036 | 0.891 ± 0.023     |
| random_forest  | 0.908 ± 0.020     | 0.979 ± 0.003 | 0.039 ± 0.003    | 0.137 ± 0.007 | 0.833 ± 0.028 | 0.889 ± 0.021     |
| knn            | 0.861 ± 0.031     | 0.962 ± 0.010 | 0.045 ± 0.006    | 0.401 ± 0.075 | 0.780 ± 0.031 | 0.852 ± 0.017     |
| svm            | 0.834 ± 0.022     | 0.951 ± 0.013 | 0.064 ± 0.003    | 0.236 ± 0.015 | 0.641 ± 0.059 | 0.751 ± 0.040     |
| logistic       | 0.744 ± 0.038     | 0.929 ± 0.013 | 0.072 ± 0.006    | 0.233 ± 0.018 | 0.529 ± 0.030 | 0.692 ± 0.013     |
| baseline       | 0.157 ± 8.87e-04  | 0.500 ± 0.000 | 0.132 ± 6.09e-04 | 0.435 ± 0.001 | 0.000 ± 0.000 | 0.500 ± 0.000     |

In this table, f1 and balanced accuracy use a cut-off of 0.5, not the tuned one.

## Columns not used

age_group (you asked for it); age (you asked for it)

## Notes

- Task chosen from the target values: classification. Set --task to override.

Seed 0. Settings, versions and column details are in meta.json.
