# Which customers will leave?

**Supervised, two unequal classes.** Data: 3,150 customers of an Iranian telecom company; 495 left
([source](../datasets.md)).

```bash
scripts/run_use_cases.sh churn
```

Settings: [`use_cases/churn.yaml`](../../use_cases/churn.yaml). Full output:
[check](../results/churn_check.md), [report](../results/churn.md).

## Result on 635 held-out rows

| model | average precision | ROC AUC | F1 at the tuned cut-off |
|---|---|---|---|
| boosting_large | 0.920 [0.872, 0.960] | 0.979 [0.965, 0.991] | 0.853 [0.787, 0.913] |
| baseline | 0.159 [0.128, 0.197] | 0.500 | 0.000 |

In cross-validation, the three tree models lie close together (0.912 to 0.928) and logistic regression is far
behind (0.749), so the effects are not simple straight lines.

**Calibration was needed.** Before it, the chosen model had a worse log loss in cross-validation than the smaller boosting
model (0.171 against 0.132), because its probabilities were too confident. `calibrate: sigmoid` brought it to 0.120.

## What to notice

**Copies.** `check` finds 344 rows that repeat another row's inputs. By default, copies stay on one side of each
split. I also ran it with `--duplicates keep`, which lets them cross ([report](../results/churn_split_copies.md)).
Average precision on the test was 0.920 either way, and 0.937 against 0.928 in cross-validation. So on this
data the copies matter little. You only know that after checking.

**Contradictions.** 15 sets of identical inputs have different outcomes. No model can get all of them right.

## Limits

- UCI says the data was collected over 12 months but gives no dates per row, so a test on later customers is
  impossible. Expect a real deployment to do worse.
- `complains` may be recorded shortly before a customer leaves. Check how much warning it gives.
- Age and age group are left out on purpose, but other columns can stand in for them.
- Use a score like this to offer help, not to give worse service to people who are likely to leave.
