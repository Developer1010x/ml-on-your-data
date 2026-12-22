# ml-on-your-data, explained

A teaching companion to the code. It assumes you can read Python and have heard of cross-validation,
but not that you have built a training tool before. Every claim about the code points to a file.

scikit-learn does the learning here. The work in this repository is everything around it: deciding what
the columns are, splitting honestly, keeping labels out of features, comparing with something simple,
and saying plainly when the result is not good enough.

---

## 1. The path of a table

```
file -> io.read_table        parse, reject broken files
     -> schema.infer_schema  what is each column? (fixed once, stored in the bundle)
     -> schema.prepare       numbers, category strings, date parts (learns nothing)
     -> split.holdout        put the test rows away
     -> models.candidates    Pipeline(prepare -> hybrid features -> model) for each candidate
     -> cross-validation     on the training rows only; pick the best mean score
     -> one test             chosen model and baseline, same rows, with intervals
     -> bundle.save          model.skops + meta.json + report.md
```

The line that matters is between `prepare` and the pipeline. `prepare` applies fixed rules to one row at
a time. Anything that needs *statistics of the data* (a median, a scale, the average target per city, a
vocabulary, cluster centres) is a step inside a scikit-learn `Pipeline`, so it is refitted on the training
part of every fold.

One exception, stated for honesty: column *types* are decided from the whole table, including future test
rows. That uses facts such as "this column has 12 distinct values", never the target.

## 2. Leakage: three kinds, three defences

**A column that knows the answer.** `casual + registered = cnt` in the bike data; the length of a sales
call in the bank data. `check.py` fits a small cross-validated tree on each column alone and flags
near-perfect ones, and fits one linear model to find exact sums. It cannot flag the call length, because
that column is only a strong hint. Only someone who knows how the data was made can. That is why the
"use your own data" page tells people to go through their columns by hand.

**A step fitted on too much.** The classic mistake is to replace each city by its average target and then
split. With a random target and many cities, that makes noise look predictable.
`tests/test_leakage.py::test_the_random_label_test_can_fail` makes this mistake on purpose, to show that
the random-label test detects it. The correct way is target encoding inside the fold, *and*
cross-fitted within the training part, so that a training row is never encoded with its own label.
`UnitTargetEncoder` in `features.py` wraps scikit-learn's `TargetEncoder` to do this by group.

**Related rows on both sides.** If a customer has ten rows, or an export has copies, a model can recognise
rather than predict. `split.py` gives every row a *unit code*: its group, or the hash of its inputs. A unit
is never divided. Copies are handled by default, because nobody remembers to ask.

### Why the hidden columns

Stacking and calibration run their own cross-validation *inside* the training fold. If they split at
random while the outer loop splits by customer, the leak returns one level down. scikit-learn can pass
`groups` through nested estimators with metadata routing, but every layer must request it. Here the unit and
time codes travel as two hidden columns of `X`, and one splitter, `Folds`, reads them wherever it is used.
The preprocessing step selects columns by name, so the codes are never model inputs.

## 3. Time

With `time` set, each fold trains on the past and scores on what follows. Splits are made between distinct
timestamps, so two rows from the same hour are never separated. `gap` leaves out timestamps between training
and test, for targets that are only known later.

`mlyd lags` looks past values up **by elapsed time**, not by "the row 24 lines above". The bike data has
missing hours, so counting lines would silently shift the lag.

For a series, the mean is far too weak a baseline. `naive_column` adds "the same hour last week". A
forecast that cannot beat it is not worth running.

## 4. Choosing and testing

Several candidates are compared by cross-validation, and the best mean wins. That mean is optimistic: pick
the best of ten noisy numbers and you pick some luck. So the winner is scored once on the held-out rows, with
the baseline scored on the *same* rows.

The intervals are percentile bootstrap intervals from resampling the test rows. Rows are drawn by unit, or in
blocks of consecutive times for time splits, because related rows carry less information than their count
suggests. The verdict uses the interval of the *difference* between model and baseline. Two overlapping
intervals can still hide a clear difference, since both models meet the same easy and hard rows.

What the interval leaves out: another training sample or another seed would give another model. It describes
this model on data like this.

"Used once" holds within one run. If you change settings, train again and look again, you are choosing with
the test set. `compare` exists for that: it never scores those rows.

## 5. Semi-supervised learning

Three methods, all from scikit-learn:

- **Self-training**: fit on the labelled rows, label the unlabelled rows it is at least 90% sure about, repeat.
  It amplifies whatever the first model believes, including its mistakes.
- **Label propagation and label spreading**: connect each row to its 10 nearest neighbours and let labels flow
  along the graph. Spreading may revise given labels a little; propagation keeps them fixed.

The comparison is the point. `semi.py` fits a supervised-only model on the same labelled rows, in the same
folds. A semi-supervised method is saved only if its mean is better *and* it wins at least 80% of the folds; otherwise the
labelled-only model is saved.

That second condition was added after the spam example. My first rule took the best mean. With 80 training labels it picked
self-training for a gain of 0.009, with a win in 2 of 5 folds. On 1,500 new messages self-training was the worse model. One
example does not prove the new rule is best, but "win by a hair on a tiny sample" is clearly too weak a reason.

`compare` hides labels at random many times, because one draw
of 20 labels says very little, and prints "helps", "hurts" or "no clear difference". The rule is that at least
80% of the draws must agree with the average. It is a rule of thumb, not a significance test: the draws share one
test set.

Unlabelled rows that are copies of test rows, or belong to a test group, are removed from training.

## 6. Unsupervised learning without overselling

A clustering algorithm always answers. To judge the answer, `unsupervised.py` asks two questions:

1. **Would the same groups come back?** Fit on two random 80% subsamples and compare the labels on shared rows
   with the adjusted Rand index (1 is identical, 0 is chance), ten times.
2. **Is there more structure than chance?** Shuffle every column separately. Each column keeps its own
   distribution, but any relation between columns is destroyed. Cluster that too. If the silhouette is no better
   on the real data, the "segments" come from the shapes of single columns.

The most separated *stable* candidate wins. Two cautions: silhouette favours round, equal clusters, so HDBSCAN is
at a disadvantage; and its noise rows are left out of its silhouette, so read the noise share next to it.

For anomalies there is no honest way to choose a detector without labels, so it is fixed in advance. Labels, if
present, score the result and never change it. A crude rule (`largest_z`) is always shown for comparison.

## 7. Hybrid, defined

In this repository a model is **hybrid** if it does at least one of these:

- **Unsupervised features**: k-means distances (`cluster`) or an isolation-forest score (`anomaly`), learned from
  the training rows, are added to the inputs of a supervised model.
- **Stacking** (`stack`): a final model combines the predictions of several different models, and is trained only
  on out-of-fold predictions.

Each hybrid is a separate candidate next to its plain version, on the same folds, and the report prints the
fold-by-fold change. Tree models can already build regions like clusters by themselves, so expect small gains.

## 8. The model file

Pickle files run code when they are opened. That is a feature of pickle, not a bug, and joblib shares it. `skops`
instead stores a description of the object and builds only types it trusts. `bundle.py` adds three checks:

1. The checksum in `meta.json` must match. This catches damage, not attackers, who can rewrite both files.
2. Every type must be trusted by skops or be one of a few classes from this package. Anything else stops the load.
3. A different scikit-learn version gives a warning, because models do not move between versions reliably.

`tests/test_cli_and_bundle.py` swaps in a pickle and a pipeline that holds `subprocess.run`; both are refused. The
skops documentation still advises loading only files from sources you trust, and so does this one.

Predictions are exported to CSV, which people open in spreadsheets, where a cell starting with `=` is a formula.
Text cells and headers that start like one get a leading apostrophe.

## 9. Design choices and what they cost

| choice | instead of | cost |
|---|---|---|
| fixed settings, two boosting sizes | hyperparameter search | some accuracy; gains speed, simplicity and less selection luck |
| the saved model is the tested one | refitting on all rows | wastes the test rows; `--refit-all` changes it |
| stop on missing targets | dropping them silently | one more decision for the user |
| one-hot up to 30 categories, target encoding above | one rule for all | a threshold picked by judgement |
| hidden columns for splits | metadata routing | an unusual convention that needs this explanation |
| skops | joblib | fewer supported types; no custom functions |

## 10. Interview questions

**Why not just use AutoGluon?** For the best score on a table, use it. This tool is for understanding and checking:
few models, four kinds of learning, and tests that try to catch leakage. The README has a comparison table.

**How do you know nothing leaks?** I cannot prove it in general. I test for it: random labels must score at chance
through target encoding, clustering, anomaly scores and stacking, over three seeds. I also show that the test fails
when I plant a leak.

**A random-label test passes. What could still be wrong?** Leaks in the data itself. If a column was written after
the outcome, shuffling the labels destroys that link too, so the test cannot see it.

**Why average precision for rare classes?** ROC AUC counts false alarms relative to the huge negative class, so it
can look excellent while most alerts are wrong. Average precision is about the alerts. Its baseline is the share of
positives, not 0.5.

**Why not SMOTE or class weights?** For ranking and calibrated probabilities, they often change little beyond the
cut-off, and they distort the probabilities. I move the cut-off instead, using out-of-fold predictions.

**Why do duplicates matter?** With random labels and three copies of each row, nearest neighbours reaches an AUC above
0.95 on ordinary splits, and falls to chance when copies stay together. There is a test for both.

**When does unlabelled data hurt?** When the dense regions do not match the classes. `tests/test_semi.py` builds such a
case, and the tool reports "hurts".

**Is the bootstrap valid for time series?** Roughly. Blocks keep short-range dependence, with a length of the square root
of the number of timestamps. It cannot show what happens if next year is different.

**What would you add next?** Error rates by subgroup, a check for drift between training and new data, and nested
cross-validation for data too small to hold rows out.
