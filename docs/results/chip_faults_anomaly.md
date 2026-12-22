# Model report

- Task: anomaly
- Rows: train 1250, test 317
- Chosen: isolation_forest

## Verdict

WARNING: isolation_forest is worse than guessing. The labelled anomalies look more ordinary to it than the normal rows do (its whole ROC AUC interval is below 0.5). Do not use it to find them. Unusual rows are not the same thing as faults or fraud.

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model                | roc_auc              | average_precision    |
|----------------------|----------------------|----------------------|
| isolation_forest     | 0.382 [0.305, 0.466] | 0.043 [0.020, 0.078] |
| local_outlier_factor | 0.339 [0.195, 0.567] | 0.042 [0.023, 0.082] |
| largest_z            | 0.333 [0.177, 0.570] | 0.044 [0.023, 0.086] |

Flagged 16 rows: 0.0% of them are labelled anomalies (base rate 5.4%), which is 0.0% of all anomalies.

## What was compared

| detector             | rank stability | flag overlap | agrees with first |
|----------------------|----------------|--------------|-------------------|
| isolation_forest     | 0.864          | 0.688        | 1.000             |
| local_outlier_factor | 0.981          | 0.938        | 0.684             |
| largest_z            | 0.967          | 0.750        | 0.510             |

## Columns not used

tested_at (you asked for it)

## Notes

- The detector is fixed in advance (isolation_forest); labels never choose it. Set models to use another. The cut-off is the score exceeded by the top 16 of 317 held-out rows.

Seed 0. Settings, versions and column details are in meta.json.
