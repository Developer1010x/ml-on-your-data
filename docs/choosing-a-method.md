# Choosing a method

Start with the question, not the algorithm.

| you have | you want | use | example |
|---|---|---|---|
| a column with known answers, in categories | the category of new rows | `--target y` (classification) | [churn](use-cases/churn.md) |
| a column with known answers, as quantities | the number for new rows | `--target y` (regression) | [house prices](use-cases/house_prices.md) |
| known answers with dates | the next days or weeks | `--target y --time date`, plus `mlyd lags` | [bike demand](use-cases/bike_demand.md) |
| answers for a few rows only | the category of the rest | `--target y --task semi` | [spam](use-cases/spam.md) |
| no answers | groups of similar rows | `--task cluster` | [customer segments](use-cases/customer_segments.md) |
| no answers | rows that look odd | `--task anomaly` | [shuttle faults](use-cases/shuttle_faults.md) |
| very many number columns | fewer columns | `--task reduce` | [chip faults](use-cases/chip_faults.md) |
| answers, and a hunch that groups or oddness matter | a better predictor | `--hybrid cluster anomaly stack` | [bank marketing](use-cases/bank_marketing.md) |

**If you have answers, use them.** Anomaly detection with labels to hand usually loses to a plain
classifier, because "unusual" and "faulty" are different things.

## The supervised models

You do not have to choose: `train` tries all that fit and keeps the best in cross-validation.

| name | good at | weak at |
|---|---|---|
| `logistic`, `ridge` | small data, text, quick and easy to explain | curved effects and interactions |
| `random_forest` | solid without tuning | large files, slow on wide tables |
| `boosting_small`, `boosting_large` | most tables with a few thousand rows or more | very small data; not used with text columns |
| `knn` | smooth, low-dimensional problems | many columns; skipped above 50,000 rows |
| `svm` | small and medium data with a curved boundary | skipped above 5,000 rows |

Settings are fixed at moderate values. There is no hyperparameter search.

## Which score to read

| task | default | why |
|---|---|---|
| two balanced classes | ROC AUC | the chance that a random positive ranks above a random negative |
| two classes, rarer one under 20% | average precision | looks only at how clean the top of the ranking is; the baseline equals the share of positives |
| three or more classes | macro F1 | every class counts the same, however rare |
| regression | RMSE | punishes large errors; read MAE as the typical error |

Accuracy is not offered for two classes: with 2% fraud, "never fraud" scores 98%.

`--calibrate sigmoid` (or `isotonic`, with at least about 1,000 rows) is for when you use the
probability itself, for example to multiply it by a cost. It hardly changes the ranking.
`--threshold f1` picks the cut-off for yes/no decisions from out-of-fold predictions, never from the
test rows.

## Semi-supervised: when it can help

It assumes that rows close together, or in one dense cloud, share a label. When this is false,
unlabelled rows do harm. So `train --task semi` always fits the same data without them too, and uses
the unlabelled rows only if they win clearly. `compare --task semi --label-budget 25 50 100` hides labels in a fully labelled
table, to show what more labels would buy. Labelling another 50 rows often beats any algorithm.

## Clusters are not facts

k-means returns k groups for any table, even random numbers. Look at three things: the silhouette
against the *shuffled* silhouette (is there more structure than chance?), stability (do the same groups
come back on a resample?), and whether someone who knows the subject finds the groups useful. The tool
checks the first two. It cannot check the third.
