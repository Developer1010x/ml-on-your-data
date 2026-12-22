# Model report

- Task: classification
- Target: failed
- Split: time
- Rows: train 1250, test 317
- Classes: no 1463, yes 104
- Positive class: yes
- Chosen: boosting_small
- Decision threshold: 0.500

## Verdict

WARNING: boosting_small is not clearly better than baseline on held-out average_precision (the 95% interval includes zero). WARNING: at the cut-off 0.50 it never predicts yes. Use the probabilities as a ranking, or set threshold to f1 or a lower number.

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model          | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|----------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| boosting_small | 0.071 [0.033, 0.161] | 0.540 [0.378, 0.701] | 0.053 [0.021, 0.090]    | 0.294                      | 0.000 [0.000, 0.000] | 0.500             |
| baseline       | 0.054 [0.021, 0.091] | 0.500 [0.500, 0.500] | 0.051 [0.023, 0.083]    | 0.211                      | 0.000 [0.000, 0.000] | 0.500             |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by average_precision (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model                  | average_precision | roc_auc       | brier         | log_loss      | f1            | balanced_accuracy |
|------------------------|-------------------|---------------|---------------|---------------|---------------|-------------------|
| boosting_small         | 0.211 ± 0.230     | 0.627 ± 0.162 | 0.053 ± 0.040 | 0.294 ± 0.238 | 0.000 ± 0.000 | 0.500 ± 0.000     |
| boosting_small+anomaly | 0.204 ± 0.229     | 0.632 ± 0.169 | 0.053 ± 0.039 | 0.294 ± 0.241 | 0.000 ± 0.000 | 0.500 ± 0.000     |
| random_forest          | 0.108 ± 0.058     | 0.576 ± 0.161 | 0.060 ± 0.036 | 0.241 ± 0.105 | 0.000 ± 0.000 | 0.500 ± 0.000     |
| logistic+anomaly       | 0.077 ± 0.045     | 0.496 ± 0.131 | 0.130 ± 0.063 | 0.918 ± 0.388 | 0.068 ± 0.075 | 0.507 ± 0.047     |
| logistic               | 0.076 ± 0.045     | 0.496 ± 0.130 | 0.132 ± 0.063 | 0.930 ± 0.383 | 0.067 ± 0.074 | 0.507 ± 0.046     |
| baseline               | 0.056 ± 0.039     | 0.500 ± 0.000 | 0.055 ± 0.032 | 0.227 ± 0.088 | 0.000 ± 0.000 | 0.500 ± 0.000     |

## Did the hybrid steps help?

| hybrid                 | compared with  | mean improvement in average_precision | folds improved |
|------------------------|----------------|---------------------------------------|----------------|
| logistic+anomaly       | logistic       | +0.0003                               | 2 of 5         |
| boosting_small+anomaly | boosting_small | -0.0069                               | 3 of 5         |

## Columns not used

tested_at (you asked for it)

## Notes

- Task chosen from the target values: classification. Set --task to override.

Seed 0. Settings, versions and column details are in meta.json.
