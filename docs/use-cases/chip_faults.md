# Which chips will fail their test?

**Three methods on hard data, and none of them is good enough.** Data: 1,567 production runs with 590 sensors from a
semiconductor factory; 104 failed ([source](../datasets.md)). The last 20% of the time range is the test.

```bash
scripts/run_use_cases.sh chip_faults
```

## 1. Anomaly detection without labels

[Settings](../../use_cases/chip_faults_anomaly.yaml), [report](../results/chip_faults_anomaly.md)

| detector | ROC AUC on 317 later runs |
|---|---|
| isolation_forest | 0.382 [0.305, 0.466] |
| local_outlier_factor | 0.339 [0.195, 0.567] |
| largest_z | 0.333 [0.177, 0.570] |

The verdict says **"worse than guessing"**. None of the 16 flagged runs failed. The failed runs in this period look more
ordinary than the others. An unusual sensor reading is not a fault.

It is tempting to turn the score around and call 0.38 a 0.62. Do not: there are few failures in the test, and nobody
expected this direction before seeing the labels.

## 2. Supervised, with and without an anomaly score (hybrid)

[Settings](../../use_cases/chip_faults_supervised.yaml), [report](../results/chip_faults_supervised.md)

| model | average precision on the test | ROC AUC |
|---|---|---|
| boosting_small | 0.071 [0.033, 0.161] | 0.540 [0.378, 0.701] |
| baseline | 0.054 [0.021, 0.091] | 0.500 |

The verdict is a **warning**: not clearly better than the baseline, and at a cut-off of 0.5 it never predicts a failure. The hybrid step did not help either. Adding the anomaly
score changed average precision by -0.0069 for boosting (better in 3 of 5 folds) and by +0.0003 for logistic regression
(2 of 5).

Cross-validation gave 0.211 with a standard deviation of 0.230 between folds. Those folds are different periods, so the
relation between sensors and failures seems to change over time. A shuffled split would hide that.

## 3. Fewer columns

[Settings](../../use_cases/chip_sensors_reduce.yaml), [report](../results/chip_sensors_reduce.md)

PCA keeps 90% of the training variance with 113 components, down from 1,124 prepared columns (590 sensors plus a marker for each
sensor with gaps). On held-out runs those components keep only **66%**. The two halves of the training data also give different
components (stability 0.67). So the "90%" that PCA reports about its own training data would have been misleading.

## What to do in practice

Do not deploy any of these. Ask the process engineers which sensors matter, collect more failures, and test again on a
later period.
