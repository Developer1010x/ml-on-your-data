# Model report

- Task: regression
- Target: cnt
- Split: time
- Rows: train 13879, test 3476
- Chosen: ridge

## Verdict

ridge beats baseline on held-out rmse (the 95% interval excludes zero). ridge beats naive: cnt_lag_168h on held-out rmse (the 95% interval excludes zero).

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model               | rmse (lower is better)  | mae (lower is better)   | r2                      |
|---------------------|-------------------------|-------------------------|-------------------------|
| ridge               | 96.38 [87.17, 104.90]   | 60.83 [54.69, 67.13]    | 0.809 [0.768, 0.848]    |
| baseline            | 232.68 [219.44, 246.69] | 175.01 [165.57, 185.88] | -0.114 [-0.167, -0.073] |
| naive: cnt_lag_168h | 112.52 [100.12, 125.83] | 65.46 [57.57, 74.94]    | 0.740 [0.664, 0.800]    |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by rmse (lower is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model          | rmse           | mae            | r2             |
|----------------|----------------|----------------|----------------|
| ridge          | 79.79 ± 12.28  | 51.35 ± 6.795  | 0.749 ± 0.063  |
| boosting_small | 83.03 ± 14.37  | 53.04 ± 10.13  | 0.724 ± 0.097  |
| boosting_large | 85.13 ± 16.09  | 53.21 ± 10.93  | 0.706 ± 0.123  |
| random_forest  | 86.28 ± 19.10  | 53.04 ± 11.67  | 0.697 ± 0.148  |
| knn            | 94.47 ± 21.87  | 61.73 ± 12.69  | 0.641 ± 0.140  |
| baseline       | 180.36 ± 47.55 | 137.96 ± 34.21 | -0.215 ± 0.203 |

## Columns not used

weathersit (you asked for it); temp (you asked for it); atemp (you asked for it); hum (you asked for it); windspeed (you asked for it); casual (you asked for it); registered (you asked for it)

## Notes

- svm skipped: training time grows faster than the square of the rows (limit 5000).
- naive_column is empty in 39 test rows; the training mean is used there.

Seed 0. Settings, versions and column details are in meta.json.
