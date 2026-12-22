# Unusual states in shuttle sensor data

**Anomaly detection, where it works.** Data: 12,345 readings of eight sensors from NASA's space shuttle; 7.4% of the
held-out rows are not in the normal state ([source](../datasets.md)).

```bash
scripts/run_use_cases.sh shuttle_faults
```

Settings: [`use_cases/shuttle_faults.yaml`](../../use_cases/shuttle_faults.yaml). Full output:
[report](../results/shuttle_faults.md).

The labels are never used for training or for choosing the detector. They only score the result.

## Result on 2,472 held-out rows

| detector | ROC AUC | average precision |
|---|---|---|
| isolation_forest (fixed in advance) | 0.997 [0.995, 0.999] | 0.972 [0.957, 0.985] |
| largest_z (the most extreme single value) | 0.987 [0.977, 0.993] | 0.851 [0.792, 0.911] |
| local_outlier_factor | 0.481 [0.433, 0.533] | 0.131 [0.094, 0.194] |

Of the 124 flagged rows, 98.4% are labelled anomalies. They are 67.0% of all anomalies, because the setting flags 5%
of rows and more than 5% are anomalous.

## What to notice

- **The crude rule nearly keeps up.** These anomalies are extreme values, which makes this an easy benchmark.
- **A respected method fails.** Local outlier factor looks for rows that are lonelier than their neighbours. Here the
  anomalies form dense groups of their own, which is a likely reason that it does no better than guessing.
- Without labels, you could not have known which of the three to believe. Compare with
  [chip faults](chip_faults.md), where all of them fail.

## Limits

- This follows a common benchmark convention: the common class 4 is removed and all rare classes count as anomalies.
  "Anomaly" here means a rare operating state, not necessarily a fault.
- The publisher shuffled the rows, so time order cannot be respected.
