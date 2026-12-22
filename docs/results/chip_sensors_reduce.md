# Model report

- Task: reduce
- Rows: train 1254, test 313
- Chosen: pca with 113 components

## Verdict

113 components keep 66% of the variance of held-out rows, from 1124 prepared columns. Variance kept says nothing about usefulness for predicting a particular target.

## What was compared

| components | variance kept train | variance kept heldout |
|------------|---------------------|-----------------------|
| 1          | 0.072               | 0.007                 |
| 2          | 0.135               | 0.008                 |
| 3          | 0.192               | 0.008                 |
| 5          | 0.279               | 0.013                 |
| 10         | 0.433               | 0.022                 |
| 20         | 0.572               | 0.043                 |
| 50         | 0.738               | 0.144                 |
| 113        | 0.901               | 0.665                 |

Stability 0.672 (overlap of the component spaces from two halves of the data, 1 is identical). Trustworthiness 0.994 (close neighbours preserved).

## Columns not used

tested_at (you asked for it); failed (you asked for it)

Seed 0. Settings, versions and column details are in meta.json.
