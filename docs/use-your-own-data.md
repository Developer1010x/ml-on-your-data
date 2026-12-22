# Use your own data

You need one table, saved as CSV (UTF-8) or Parquet, with **one row per thing you want to predict**
(a customer, a house, an hour) and **one column per fact** you know about it. From Excel, use "Save As"
and pick "CSV UTF-8".

The commands below use `my.csv` and a column called `churn`. Replace both with your own names.

## 1. Install

```bash
git clone https://github.com/Developer1010x/ml-on-your-data
cd ml-on-your-data
uv sync
```

[uv](https://docs.astral.sh/uv/) installs Python and the libraries into this folder only.

## 2. Look before you train

```bash
uv run mlyd check --data my.csv --target churn
```

Read every warning. The three that matter most:

| warning | what to do |
|---|---|
| **Possible leakage** | A column nearly gives away the answer. Ask: *would I know this value at the moment I need the prediction?* If not, add it to `--drop`. |
| **Rows repeat the inputs of an earlier row** | Find out whether they are real repeats or an export mistake. |
| **Looks like an ID** | Nothing. IDs are ignored. If it is a real measurement, add it to `--keep`. |

`check` cannot catch every leak. It only sees columns that give the answer away almost completely. A
column like "length of the sales call" is weaker than that and just as wrong, because the call has
ended by the time you know it. Go through your columns one by one and ask the question above.

## 3. Train

```bash
uv run mlyd train --data my.csv --target churn --out models/churn
```

Read the **Verdict** first. If it says WARNING, the model is not clearly better than always giving the
same answer, and you should not use it. More rows or better columns help more than other settings.

Two questions decide whether the scores can be trusted:

- **Do several rows belong to the same person, shop or machine?** Add `--group customer_id`. Otherwise
  the model is tested on people it has already met.
- **Will you predict the future from the past?** Add `--time date_column`. Otherwise the model is
  tested on days between the days it learned from, which is easier than your real task.

## 4. Predict

```bash
uv run mlyd predict --model models/churn --data new.csv --out predictions.csv --keep customer_id
```

`new.csv` needs the same columns, without the target. Columns the model does not know are ignored.
Categories it has never seen are reported and treated as unknown.

## 5. Check again later

When the real outcomes arrive, score the saved model on them:

```bash
uv run mlyd evaluate --model models/churn --data last_month.csv
```

The world changes, so a model that was good in January can be poor in June.

## Save your settings

Put them in a file, so that you can repeat the run:

```yaml
# churn.yaml
data: my.csv          # relative to this file
target: churn
group: customer_id
drop: [cancel_reason]
```

```bash
uv run mlyd train --config churn.yaml --out models/churn
```

Every flag has the same name in the file, with `_` in place of `-`. `uv run mlyd train --help` lists them.

## Python instead of the command line

```python
import mlyd

report = mlyd.check("my.csv", target="churn")
model = mlyd.train("my.csv", target="churn", group="customer_id")
print(model.report())
model.save("models/churn")
predictions, notes = mlyd.predict("models/churn", "new.csv", keep=["customer_id"])
```

A pandas DataFrame works wherever a file path does.

## When something goes wrong

| message | meaning |
|---|---|
| `there is no column 'x'. Did you mean ...` | A spelling or capital letter differs. |
| `has a single class` | Every row has the same outcome. There is nothing to tell apart. |
| `Only N rows with a target` | At least 50 are needed. A few hundred is a sensible start. |
| `N rows have no value in 'x'` | Decide: `--task semi` learns from them, `--missing-target drop` ignores them. |
| `too many for classes` | The target is an ID, free text, or a number stored as text. |
| `Too few rows for some classes` | Merge or remove outcomes that occur fewer than 5 times. |
| `held numbers in training but has values that are not numbers` | The new file has text in a number column. |
| `is not UTF-8 text` | Save the file again as "CSV UTF-8". |

## Before you use a model on people

A model repeats the patterns in its data, including unfair ones. Leave out protected attributes, but do
not assume that this makes it fair: a postcode can stand in for ethnicity. Compare the error rates of
the groups you care about (this tool does not do that for you), keep a person in charge of decisions
that matter, and check which laws apply.

A trained model also remembers some of its data: `meta.json` lists category values, and a text model
stores its vocabulary. Do not share a model folder if the training table is confidential.
