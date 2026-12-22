# Comparison

- Task: semi
- Target: label
- Split: random
- Rows: train 4472, test 1102
- Classes: ham 4827, spam 747
- Positive class: spam

## 10 random draws of labels per row, scored by average_precision on held-out rows

| labels | method            | mean  | sd    | gain over supervised | better in | worse in | effect    |
|--------|-------------------|-------|-------|----------------------|-----------|----------|-----------|
| 20     | supervised_only   | 0.570 | 0.103 | +0.000               | 0         | 0        | reference |
| 20     | self_training     | 0.448 | 0.136 | -0.122               | 0         | 10       | hurts     |
| 20     | label_propagation | 0.269 | 0.137 | -0.301               | 0         | 10       | hurts     |
| 20     | label_spreading   | 0.336 | 0.150 | -0.234               | 1         | 9        | hurts     |
| 50     | supervised_only   | 0.750 | 0.158 | +0.000               | 0         | 0        | reference |
| 50     | self_training     | 0.668 | 0.213 | -0.082               | 1         | 9        | hurts     |
| 50     | label_propagation | 0.458 | 0.212 | -0.292               | 0         | 10       | hurts     |
| 50     | label_spreading   | 0.520 | 0.226 | -0.230               | 0         | 10       | hurts     |
| 100    | supervised_only   | 0.876 | 0.043 | +0.000               | 0         | 0        | reference |
| 100    | self_training     | 0.758 | 0.164 | -0.118               | 1         | 9        | hurts     |
| 100    | label_propagation | 0.515 | 0.173 | -0.361               | 0         | 10       | hurts     |
| 100    | label_spreading   | 0.637 | 0.173 | -0.239               | 0         | 10       | hurts     |
| 300    | supervised_only   | 0.958 | 0.014 | +0.000               | 0         | 0        | reference |
| 300    | self_training     | 0.928 | 0.021 | -0.031               | 0         | 10       | hurts     |
| 300    | label_propagation | 0.796 | 0.080 | -0.162               | 0         | 10       | hurts     |
| 300    | label_spreading   | 0.832 | 0.061 | -0.126               | 0         | 10       | hurts     |

## Notes

- Labels were hidden at random. Real labels are rarely missing at random.

