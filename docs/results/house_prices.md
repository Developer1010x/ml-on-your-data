# Model report

- Task: regression
- Target: price_per_unit_area
- Split: group
- Rows: train 335, test 79
- Chosen: svm

## Verdict

svm beats baseline on held-out rmse (the 95% interval excludes zero).

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model    | rmse (lower is better) | mae (lower is better) | r2                         |
|----------|------------------------|-----------------------|----------------------------|
| svm      | 6.755 [5.138, 8.373]   | 4.804 [3.759, 5.991]  | 0.715 [0.478, 0.837]       |
| baseline | 13.13 [10.57, 15.44]   | 10.93 [8.498, 13.45]  | -0.077 [-0.431, -1.79e-04] |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by rmse (lower is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model          | rmse          | mae           | r2             |
|----------------|---------------|---------------|----------------|
| svm            | 8.175 ± 2.330 | 5.494 ± 0.827 | 0.630 ± 0.122  |
| random_forest  | 8.293 ± 1.982 | 5.626 ± 0.328 | 0.618 ± 0.103  |
| boosting_small | 8.494 ± 2.041 | 5.626 ± 0.437 | 0.600 ± 0.104  |
| knn            | 8.676 ± 2.188 | 5.912 ± 0.615 | 0.579 ± 0.129  |
| ridge          | 8.828 ± 2.370 | 6.269 ± 0.794 | 0.566 ± 0.136  |
| boosting_large | 8.833 ± 2.179 | 5.701 ± 0.400 | 0.567 ± 0.121  |
| baseline       | 13.67 ± 2.086 | 10.73 ± 1.021 | -0.029 ± 0.018 |

## Columns not used

no (looks like a row number or ID)

## Notes

- Task chosen from the target values: regression. Set --task to override.

Seed 0. Settings, versions and column details are in meta.json.
