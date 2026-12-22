# Model report

- Task: classification
- Target: y
- Split: random
- Rows: train 36169, test 9042
- Classes: no 39922, yes 5289
- Positive class: yes
- Chosen: stack
- Decision threshold: 0.500

## Verdict

stack beats baseline on held-out average_precision (the 95% interval excludes zero).

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model    | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|----------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| stack    | 0.431 [0.396, 0.466] | 0.793 [0.778, 0.809] | 0.084 [0.080, 0.089]    | 0.293                      | 0.341 [0.311, 0.374] | 0.609             |
| baseline | 0.117 [0.110, 0.124] | 0.500 [0.500, 0.500] | 0.103 [0.098, 0.109]    | 0.361                      | 0.000 [0.000, 0.000] | 0.500             |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by average_precision (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model                          | average_precision | roc_auc       | brier            | log_loss         | f1            | balanced_accuracy |
|--------------------------------|-------------------|---------------|------------------|------------------|---------------|-------------------|
| stack                          | 0.460 ± 0.012     | 0.800 ± 0.008 | 0.082 ± 0.001    | 0.287 ± 0.003    | 0.352 ± 0.019 | 0.613 ± 0.008     |
| boosting_small                 | 0.457 ± 0.012     | 0.799 ± 0.006 | 0.081 ± 9.54e-04 | 0.284 ± 0.003    | 0.335 ± 0.019 | 0.605 ± 0.008     |
| boosting_large                 | 0.451 ± 0.014     | 0.798 ± 0.006 | 0.082 ± 0.001    | 0.286 ± 0.004    | 0.378 ± 0.016 | 0.625 ± 0.007     |
| boosting_small+cluster+anomaly | 0.451 ± 0.010     | 0.796 ± 0.006 | 0.082 ± 9.53e-04 | 0.286 ± 0.003    | 0.328 ± 0.021 | 0.602 ± 0.009     |
| random_forest                  | 0.450 ± 0.011     | 0.794 ± 0.009 | 0.082 ± 8.54e-04 | 0.288 ± 0.004    | 0.318 ± 0.017 | 0.598 ± 0.007     |
| logistic+cluster+anomaly       | 0.415 ± 0.012     | 0.772 ± 0.008 | 0.085 ± 8.27e-04 | 0.299 ± 0.003    | 0.286 ± 0.018 | 0.585 ± 0.007     |
| logistic                       | 0.412 ± 0.013     | 0.768 ± 0.008 | 0.086 ± 9.22e-04 | 0.300 ± 0.003    | 0.287 ± 0.016 | 0.585 ± 0.006     |
| knn                            | 0.371 ± 0.015     | 0.737 ± 0.009 | 0.089 ± 0.001    | 0.928 ± 0.071    | 0.275 ± 0.018 | 0.581 ± 0.007     |
| baseline                       | 0.117 ± 8.74e-05  | 0.500 ± 0.000 | 0.103 ± 6.69e-05 | 0.361 ± 1.77e-04 | 0.000 ± 0.000 | 0.500 ± 0.000     |

## Did the hybrid steps help?

| hybrid                         | compared with  | mean improvement in average_precision | folds improved |
|--------------------------------|----------------|---------------------------------------|----------------|
| logistic+cluster+anomaly       | logistic       | +0.0030                               | 5 of 5         |
| boosting_small+cluster+anomaly | boosting_small | -0.0064                               | 0 of 5         |
| stack                          | boosting_small | +0.0032                               | 4 of 5         |

## Columns not used

duration (you asked for it)

## Notes

- Task chosen from the target values: classification. Set --task to override.
- 16 rows repeat another row's inputs. Copies are kept on the same side of every split.
- svm skipped: training time grows faster than the square of the rows (limit 5000).

Seed 0. Settings, versions and column details are in meta.json.
