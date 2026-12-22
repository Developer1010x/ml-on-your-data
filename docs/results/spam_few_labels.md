# Model report

- Task: semi
- Target: label
- Split: random
- Rows: train labelled 80, train unlabelled 3571, test 20
- Classes: ham 78, spam 22
- Positive class: spam
- Chosen: supervised_only
- Decision threshold: 0.258

## Verdict

The unlabelled rows did not clearly help: no method beat training on the labelled rows alone in at least 80% of the folds, so the labelled-only model was saved.

## Held-out rows

Brackets hold 95% bootstrap intervals.

| model           | average_precision    | roc_auc              | brier (lower is better) | log_loss (lower is better) | f1                   | balanced_accuracy |
|-----------------|----------------------|----------------------|-------------------------|----------------------------|----------------------|-------------------|
| supervised_only | 0.830 [0.417, 1.000] | 0.938 [0.790, 1.000] | 0.142 [0.064, 0.232]    | 0.451                      | 0.667 [0.000, 1.000] | 0.750             |
| baseline        | 0.200 [0.050, 0.400] | 0.500 [0.500, 0.500] | 0.161 [0.078, 0.271]    | 0.502                      | 0.000 [0.000, 0.000] | 0.500             |

## Cross-validation on the training rows

Mean ± standard deviation over folds, ranked by roc_auc (higher is better). The winner's score here is slightly optimistic, because it was picked for being the best.

| model             | average_precision | roc_auc       | brier         | log_loss      | f1            | balanced_accuracy |
|-------------------|-------------------|---------------|---------------|---------------|---------------|-------------------|
| self_training     | 0.903 ± 0.144     | 0.936 ± 0.088 | 0.166 ± 0.020 | 0.509 ± 0.045 | 0.000 ± 0.000 | 0.500 ± 0.000     |
| supervised_only   | 0.919 ± 0.113     | 0.927 ± 0.101 | 0.154 ± 0.020 | 0.478 ± 0.045 | 0.000 ± 0.000 | 0.500 ± 0.000     |
| label_spreading   | 0.772 ± 0.146     | 0.909 ± 0.041 | 0.104 ± 0.030 | 0.305 ± 0.077 | 0.577 ± 0.165 | 0.735 ± 0.100     |
| label_propagation | 0.732 ± 0.129     | 0.805 ± 0.130 | 0.171 ± 0.043 | 0.647 ± 0.199 | 0.167 ± 0.236 | 0.550 ± 0.075     |

In this table, f1 and balanced accuracy use a cut-off of 0.5, not the tuned one.

Seed 0. Settings, versions and column details are in meta.json.
