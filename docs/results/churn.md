# Model report

- Task: classification
- Target: churn
- Split: random
- Rows: train 2515, test 635
- Classes: 0 2655, 1 495
- Positive class: 1
- Chosen: boosting_large
- Decision threshold: 0.349

## Verdict

boosting_large beats baseline on held-out average_precision (the 95% interval excludes zero).

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model          | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|----------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| boosting_large | 0.920 [0.872, 0.960] | 0.979 [0.965, 0.991] | 0.039 [0.024, 0.054]    | 0.133                      | 0.853 [0.787, 0.913] | 0.905             |
| baseline       | 0.159 [0.128, 0.197] | 0.500 [0.500, 0.500] | 0.134 [0.112, 0.160]    | 0.438                      | 0.000 [0.000, 0.000] | 0.500             |

## Calibration (sigmoid)

| cross-validated score (lower is better) | before | after |
|-----------------------------------------|--------|-------|
| brier                                   | 0.038  | 0.034 |
| log_loss                                | 0.171  | 0.120 |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by average_precision (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model          | average_precision | roc_auc       | brier         | log_loss      | f1            | balanced_accuracy |
|----------------|-------------------|---------------|---------------|---------------|---------------|-------------------|
| boosting_large | 0.928 ± 0.022     | 0.981 ± 0.008 | 0.038 ± 0.007 | 0.171 ± 0.042 | 0.832 ± 0.041 | 0.888 ± 0.027     |
| boosting_small | 0.913 ± 0.027     | 0.978 ± 0.009 | 0.039 ± 0.007 | 0.132 ± 0.023 | 0.808 ± 0.030 | 0.874 ± 0.022     |
| random_forest  | 0.912 ± 0.027     | 0.977 ± 0.008 | 0.041 ± 0.006 | 0.144 ± 0.016 | 0.809 ± 0.039 | 0.872 ± 0.032     |
| knn            | 0.870 ± 0.033     | 0.962 ± 0.016 | 0.047 ± 0.006 | 0.292 ± 0.147 | 0.766 ± 0.031 | 0.850 ± 0.006     |
| svm            | 0.833 ± 0.030     | 0.950 ± 0.009 | 0.067 ± 0.011 | 0.240 ± 0.035 | 0.641 ± 0.045 | 0.745 ± 0.026     |
| logistic       | 0.749 ± 0.034     | 0.931 ± 0.009 | 0.070 ± 0.008 | 0.225 ± 0.022 | 0.565 ± 0.055 | 0.710 ± 0.028     |
| baseline       | 0.156 ± 0.010     | 0.500 ± 0.000 | 0.132 ± 0.007 | 0.434 ± 0.016 | 0.000 ± 0.000 | 0.500 ± 0.000     |

In this table, f1 and balanced accuracy use a cut-off of 0.5, not the tuned one.

## Columns not used

age_group (you asked for it); age (you asked for it)

## Notes

- Task chosen from the target values: classification. Set --task to override.
- 344 rows repeat another row's inputs. Copies are kept on the same side of every split.

Seed 0. Settings, versions and column details are in meta.json.
