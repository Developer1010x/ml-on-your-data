# Spam filter with few labels

**Semi-supervised, and an example where it does harm.** Data: 5,574 text messages in English, 13.4% spam
([source](../datasets.md)).

```bash
scripts/run_use_cases.sh spam
```

Question: labelling is slow. Can thousands of unlabelled messages replace some labels?

## 1. How many labels are enough?

[Settings](../../use_cases/spam_label_budget.yaml), [report](../results/spam_label_budget.md). Labels are hidden at random, ten
times for each budget. The numbers are mean average precision on 1,102 held-out messages.

| labels | labelled rows only | self-training | label propagation | label spreading |
|---|---|---|---|---|
| 20 | **0.570** | 0.448 | 0.269 | 0.336 |
| 50 | **0.750** | 0.668 | 0.458 | 0.520 |
| 100 | **0.876** | 0.758 | 0.515 | 0.637 |
| 300 | **0.958** | 0.928 | 0.796 | 0.832 |

**The unlabelled messages hurt every time**, for all three methods at every budget. More labels help far more than any method:
going from 50 to 100 labels adds 0.126.

A likely reason is that most messages are not spam. The first model is surest about ordinary messages, so self-training adds mainly
those and drifts towards "not spam". The graph methods connect messages by shared words, and short messages share few. I did not
test these explanations.

## 2. A small project: 100 labels

[Settings](../../use_cases/spam_few_labels.yaml), [report](../results/spam_few_labels.md)

Here 100 messages have a label (80 for training, 20 for testing) and 3,571 do not. The tool keeps the model trained on labelled rows
only, because no method beat it in at least 80% of the folds.

Was that right? 1,500 further labelled messages, used for nothing else, give the answer:

| model | average precision | F1 |
|---|---|---|
| labelled rows only (chosen) | 0.879 [0.846, 0.914] | 0.789 [0.740, 0.831] |
| self-training (forced with `--models self_training`) | 0.846 [0.804, 0.886] | 0.763 [0.712, 0.807] |

Yes, though the intervals overlap. The first version of this tool chose self-training here, for a gain of 0.009 in
cross-validation. I tightened the rule after seeing this, so this example is not independent evidence for the rule.

**Twenty test messages say almost nothing.** Their interval for average precision runs from 0.417 to 1.000. With few labels, spend some on
a proper test.

**The cut-off matters.** At 0.5, both models call nothing spam in cross-validation (F1 of 0). `threshold: f1` moved it to 0.258.

## When it does help

On data where each class forms its own connected shape, the graph methods win clearly.
`tests/test_semi.py` uses two interlocking half-moons: with 20 labels, label spreading beats the labelled-only model in every draw.

## Limits

The messages date from before 2012. Spam has changed since, and other languages need their own data. A false alarm hides a real
message, so choose the cut-off with that cost in mind.
