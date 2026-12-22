# How many bikes will be rented tomorrow?

**A forecast treated as supervised learning.** Data: 17,379 hours of a bike-sharing system, 2011 to 2012
([source](../datasets.md)).

```bash
scripts/run_use_cases.sh bike_demand
```

Settings: [`use_cases/bike_demand.yaml`](../../use_cases/bike_demand.yaml). Full output:
[check](../results/bike_check.md), [report](../results/bike_demand.md).

## Two traps in the raw table

**The answer is in the inputs.** `check` reports that the target can be computed exactly from `casual` and
`registered`, because `cnt` is their sum. A model with these columns would look perfect and be useless.

**The weather is not known in advance.** The table holds the weather *of that hour*. A day ahead you only have a weather
forecast, and the data has none. The weather columns are therefore dropped. No tool can find this trap for you.

## Turning a series into a table

```bash
uv run mlyd lags --data data/bikes.csv --time timestamp --column cnt --lags 24h 48h 168h --out data/bikes_lags.csv
```

This adds the rentals 24, 48 and 168 hours earlier. All of them are known one day ahead. Training uses the past, the test is
the last 20% of the hours, and `gap: 24` leaves a day between them.

## Result on the last 3,476 hours

| model | RMSE | MAE | R² |
|---|---|---|---|
| ridge | 96.4 [87.2, 104.9] | 60.8 [54.7, 67.1] | 0.809 [0.768, 0.848] |
| same hour last week | 112.5 [100.1, 125.8] | 65.5 [57.6, 74.9] | 0.740 [0.664, 0.800] |
| always the mean | 232.7 [219.4, 246.7] | 175.0 [165.6, 185.9] | -0.114 |

## What to notice

- **The mean is a flattering baseline.** Against it, the model cuts RMSE by more than half. Against "same hour last week",
  which costs nothing, RMSE improves by 16 and MAE by only 4.6.
- **The simplest model won.** Ridge regression beat random forest and boosting in cross-validation. Demand grew over the two
  years, and trees cannot predict above the values they were trained on. That is my explanation, not something I tested.

## Limits

- The model is trained once and used for months. Retraining each week would probably help and is not implemented.
- The forecast is a single number, without a range. For stock decisions you would want one.
