# ml-on-your-data

[![ci](https://github.com/Developer1010x/ml-on-your-data/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/ml-on-your-data/actions/workflows/ci.yml)

Bring a CSV or Parquet file and train a sensible model with one command. It covers four kinds of learning on top of
scikit-learn, compares every model with something simple, and tells you when the result is not good enough to use.

```bash
uv run mlyd check   --data my.csv --target churn                      # problems in the data
uv run mlyd train   --data my.csv --target churn --out models/churn   # choose, test once, save
uv run mlyd predict --model models/churn --data new.csv --out predictions.csv
```

- **New to this?** Follow [Use your own data](docs/use-your-own-data.md).
- **Not sure which method fits?** See [Choosing a method](docs/choosing-a-method.md).
- **Want to know why it works this way?** Read [EXPLAINED.md](EXPLAINED.md).

## Why

Training a model takes a few lines. Trusting it is harder: a column gives the answer away, copies of a row land on both
sides of a split, a clustering finds "segments" in noise. This tool spends its effort there. In the eight worked examples
below, on real data, it reports failures as plainly as successes.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the libraries into the project folder.

```bash
git clone https://github.com/Developer1010x/ml-on-your-data
cd ml-on-your-data
uv sync
uv run python scripts/get_data.py churn      # a 40 KB download, checked against a SHA-256
uv run mlyd check --config use_cases/churn.yaml
uv run mlyd train --config use_cases/churn.yaml --out models/churn
uv run mlyd predict --model models/churn --data data/churn.csv --out predictions.csv
```

Install it from this folder. The name `ml-on-your-data` was free on PyPI on 22 December 2026 and this project is not
published there, so **do not `pip install ml-on-your-data`**: whatever you got would be someone else's package.

## What it covers

| kind | methods | always compared with |
|---|---|---|
| **Supervised**: known answers | logistic / ridge regression, random forest, gradient boosting, k-NN, SVM (up to 5,000 rows) | a dummy baseline, and your own naive forecast if you name one |
| **Unsupervised**: no answers | k-means, Gaussian mixture, HDBSCAN (compared only); PCA; isolation forest, local outlier factor | the same clustering on shuffled columns; stability on resamples; a one-line anomaly rule |
| **Semi-supervised**: few answers | self-training, label propagation, label spreading | supervised training on the same labelled rows |
| **Hybrid** | see below | the plain version of the same model on the same folds |

**Hybrid** means one of two things here. (1) *Unsupervised features*: k-means distances or an anomaly score, learned from the
training rows, become extra inputs of a supervised model. (2) *Stacking*: a final model combines several different models and
is trained only on out-of-fold predictions. Both are fitted again inside every cross-validation fold.

| command | does |
|---|---|
| `check` | column types, gaps, duplicates, class imbalance, ID columns, likely leakage |
| `compare` | cross-validates all candidates, never scores the test rows, saves nothing |
| `train` | the same, then scores the winner once on held-out rows and saves it |
| `evaluate` | scores a saved model on new labelled rows |
| `predict` | writes predictions, and notes unseen categories |
| `lags` | adds past values of a column, to turn a series into a table |

The Python API has the same functions: `mlyd.train("my.csv", target="churn")`.

## Results

`scripts/run_use_cases.sh` produced every number here and on the linked pages. The full reports are in
[docs/results](docs/results). Brackets are 95% bootstrap intervals on held-out rows.

| use case | kind | result | verdict |
|---|---|---|---|
| [Customer churn](docs/use-cases/churn.md) | supervised | average precision 0.920 [0.872, 0.960], baseline 0.159 | works; needed calibration |
| [House prices](docs/use-cases/house_prices.md) | supervised, grouped | R² 0.715 [0.478, 0.837], typical error 4.8 on a median price of 38 | works; 79 test rows leave a wide interval |
| [Bike demand](docs/use-cases/bike_demand.md) | supervised, time-ordered | RMSE 96 [87, 105]; same hour last week 113; mean 233 | a modest gain over a free forecast |
| [Bank marketing](docs/use-cases/bank_marketing.md) | hybrid | average precision 0.431 [0.396, 0.466], baseline 0.117 | works; hybrid steps changed it by -0.006 to +0.003 |
| [Customer segments](docs/use-cases/customer_segments.md) | clustering | 2 stable groups, silhouette 0.29 (0.13 when shuffled) | weak groups; mostly the known sales channel |
| [Shuttle faults](docs/use-cases/shuttle_faults.md) | anomaly detection | ROC AUC 0.997 [0.995, 0.999] | works; an easy benchmark, and one of three detectors fails |
| [Chip faults](docs/use-cases/chip_faults.md) | anomaly detection, hybrid, PCA | ROC AUC 0.382 [0.305, 0.466] without labels; 0.540 [0.378, 0.701] with | **fails** |
| [Spam, few labels](docs/use-cases/spam.md) | semi-supervised | average precision with 50 labels: 0.750 without the unlabelled messages, 0.458 to 0.668 with them | **unlabelled data hurts** |

All datasets come from UCI under CC BY 4.0. Sources and creators: [docs/datasets.md](docs/datasets.md).

## How it guards against fooling you

- Everything that learns from data sits in one pipeline and is refitted in each fold.
- Copies of a row never sit on both sides of a split. `--group` does the same for a customer or machine, `--time` keeps the
  future out of training, and nested steps (stacking, calibration, target encoding) respect the same groups.
- The test rows are scored once, for the chosen model and the references. The verdict rests on the interval of the difference.
- **Random labels must score at chance**, through target encoding, cluster features, anomaly scores and stacking. A companion
  test plants a leak on purpose and checks that the alarm goes off
  ([tests/test_leakage.py](tests/test_leakage.py)).

## Model files are not harmless

A saved model is a folder with `model.skops`, `meta.json` (schema, versions, seed, settings, scores) and `report.md`. Pickle and
joblib files can run any code when opened, so they are not used. [skops](https://skops.readthedocs.io/en/stable/persistence.html)
builds only known types, and `mlyd` refuses a file with any other type. This lowers the risk but does not remove it: **only load models
from people you trust.** Models also store category values and vocabulary from your data, so share them with the same care.

Text cells in exported CSV files that a spreadsheet would run as a formula get a leading apostrophe.

## Compared with AutoML tools

Checked against their documentation and PyPI on 22 December 2026.

| | this project | [AutoGluon](https://auto.gluon.ai/stable/) 1.6 | [FLAML](https://microsoft.github.io/FLAML/) 2.8 | [PyCaret](https://pycaret.gitbook.io/docs) 3.3 |
|---|---|---|---|---|
| main aim | honest checks, few models | best accuracy | good models on a time budget | low-code workflow |
| hyperparameter search | no | yes, optional | yes | yes |
| clustering and anomaly detection | yes | not in the docs I read | not in the docs I read | yes |
| semi-supervised | yes, against labelled-only | `fit_pseudolabel`; `unlabeled_data` is documented as unused | not in the docs I read | not in the docs I read |
| group and time splits | yes, also inside nested steps | yes (`groups` is marked experimental) | yes | yes |
| images, deep learning | no | yes | text tasks | not in the docs I read |
| supported Python | 3.12+ | 3.10 to 3.13 | 3.10+ | 3.8 to 3.11 in the docs |
| last release on PyPI | not published | December 2026 | November 2026 | April 2024 |

**Use AutoGluon** when the score matters most. **Use FLAML** when compute is limited or you need a tuned gradient boosting model.
**Use PyCaret** for a notebook workflow with many models and plots, if its older Python versions suit you. Use this project to learn, to
get a careful first answer, or to check whether a problem is worth an AutoML run. I did not benchmark it against the others, and I
expect AutoGluon to win on accuracy.

## Limitations

- **Needs a table that fits in memory.** The largest one tried has 45,211 rows.
- **No hyperparameter search**, no class weights or resampling, no feature importance or explanations.
- **Not implemented:** semi-supervised regression, group and time splits together, calibration with time splits, calibration or
  threshold tuning for more than two classes, forecasting without lag columns, saving HDBSCAN.
- **The leakage check finds only near-perfect leaks.** It misses the call length in the bank data. You must still think about
  each column.
- **Intervals cover the test rows only**, not the luck of the seed or of the training sample.
- **Dates must be in ISO form** (`2026-01-31`), and decimals need a point, not a comma. Other forms are treated as text or categories.
- **Not a fairness tool.** It does not measure error rates by group. Several examples score people; read the limits on those pages
  before you copy them.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q          # 81 tests, offline, synthetic data, about a minute
```

MIT licence, see [LICENSE](LICENSE). The datasets have their own licence.
