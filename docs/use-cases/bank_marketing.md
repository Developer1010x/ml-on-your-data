# Do hybrid models beat plain ones?

**Supervised against hybrid, on the same folds.** Data: 45,211 phone calls by a Portuguese bank; 11.7% ended in a sale
([source](../datasets.md)).

```bash
scripts/run_use_cases.sh bank_marketing     # about 15 minutes on two busy CPU threads
```

Settings: [`use_cases/bank_marketing.yaml`](../../use_cases/bank_marketing.yaml). Full output:
[report](../results/bank_marketing.md).

## Result on 9,042 held-out rows

| model | average precision | ROC AUC |
|---|---|---|
| stack | 0.431 [0.396, 0.466] | 0.793 [0.778, 0.809] |
| baseline | 0.117 [0.110, 0.124] | 0.500 |

## Did the hybrid steps help?

Cross-validation on the training rows, average precision:

| hybrid | compared with | mean change | folds improved |
|---|---|---|---|
| logistic + cluster + anomaly | logistic (0.412) | +0.0030 | 5 of 5 |
| boosting_small + cluster + anomaly | boosting_small (0.457) | -0.0064 | 0 of 5 |
| stack | boosting_small (0.457) | +0.0032 | 4 of 5 |

**Hardly.** Cluster distances give the linear model a little of what trees find by themselves, and they only add noise to the
trees. Stacking wins by 0.003 and has to train all three models six times. In practice I would use `boosting_small`. The tool
picks the best score and does not weigh the cost, so that judgement is yours.

## The leak that `check` misses

The table has a column `duration`, the length of the call. It is known only when the call is over, and so is the answer. With
it, boosting reaches an average precision of 0.620 in cross-validation instead of 0.457
([report](../results/bank_with_leak.md)). `mlyd check` does not flag it, because no single column comes close to
determining the outcome. The configuration drops it by hand.

## Limits

- The rows are ordered by date (2008 to 2010), but the file has no complete date column, so this is a random split. The period
  covers a financial crisis. A test on later calls would probably look worse.
- The columns include age, job and marital status. A bank should check whether that is lawful and fair before it uses such a model
  to decide who gets an offer.
- `threshold` is 0.5 here, which finds few of the buyers (F1 0.341). Set it from the cost of a call and the value of a sale.
