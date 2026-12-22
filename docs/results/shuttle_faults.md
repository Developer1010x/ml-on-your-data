# Model report

- Task: anomaly
- Rows: train 9873, test 2472
- Chosen: isolation_forest

## Verdict

isolation_forest ranks labelled anomalies above normal rows more often than chance. Unusual rows are not the same thing as faults or fraud.

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model                | roc_auc              | average_precision    |
|----------------------|----------------------|----------------------|
| isolation_forest     | 0.997 [0.995, 0.999] | 0.972 [0.957, 0.985] |
| local_outlier_factor | 0.481 [0.433, 0.533] | 0.131 [0.094, 0.194] |
| largest_z            | 0.987 [0.977, 0.993] | 0.851 [0.792, 0.911] |

Flagged 124 rows: 98.4% of them are labelled anomalies (base rate 7.4%), which is 67.0% of all anomalies.

## What was compared

| detector             | rank stability | flag overlap | agrees with first |
|----------------------|----------------|--------------|-------------------|
| isolation_forest     | 0.987          | 0.952        | 1.000             |
| local_outlier_factor | 0.773          | 0.694        | 0.115             |
| largest_z            | 0.920          | 0.944        | 0.785             |

## Columns not used

time (you asked for it)

## Notes

- The detector is fixed in advance (isolation_forest); labels never choose it. Set models to use another. The cut-off is the score exceeded by the top 124 of 2472 held-out rows.

Seed 0. Settings, versions and column details are in meta.json.
