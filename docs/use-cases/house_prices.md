# What is a home worth?

**Supervised regression with grouped rows.** Data: 414 sales in New Taipei, Taiwan
([source](../datasets.md)). The target is the price per unit area.

```bash
scripts/run_use_cases.sh house_prices
```

Settings: [`use_cases/house_prices.yaml`](../../use_cases/house_prices.yaml). Full output:
[report](../results/house_prices.md).

## Result on 79 held-out rows

| model | RMSE | MAE | R² |
|---|---|---|---|
| svm | 6.76 [5.14, 8.37] | 4.80 [3.76, 5.99] | 0.715 [0.478, 0.837] |
| baseline (always the mean) | 13.13 [10.57, 15.44] | 10.93 [8.50, 13.45] | -0.077 |

The typical error is 4.80, where the median price is 38.45.

## What to notice

**The interval is wide.** R² could be 0.48 or 0.84. With 79 test rows, that is what the data can tell you.

**The winner hardly won.** In cross-validation, `svm` had an RMSE of 8.18 and `random_forest` 8.29, with a spread
between folds of about 2. Another seed could pick another model.

**Homes at one address stay together.** Several sales share exact coordinates. `group: location` stops the model
from being tested on a building it has already seen.

## Limits

- One district and about one year (2012 to 2013). Do not use it elsewhere or today.
- Neighbouring buildings can still fall on both sides of the split. Predicting a *new* area would be harder than
  this test suggests.
