# Data report

- Rows: 3150
- Exact duplicate rows: 300
- Rows with repeated inputs: 344
- Target: churn (classification): missing 0, classes {'0': 2655, '1': 495}

## Columns

| column                  | used as  | distinct | empty | note             |
|-------------------------|----------|----------|-------|------------------|
| call_failure            | number   | 37       | 0.0%  |                  |
| complains               | number   | 2        | 0.0%  |                  |
| subscription_length     | number   | 45       | 0.0%  |                  |
| charge_amount           | number   | 11       | 0.0%  |                  |
| seconds_of_use          | number   | 1756     | 0.0%  |                  |
| frequency_of_use        | number   | 242      | 0.0%  |                  |
| frequency_of_sms        | number   | 405      | 0.0%  |                  |
| distinct_called_numbers | number   | 92       | 0.0%  |                  |
| age_group               | dropped  | 5        | 0.0%  | you asked for it |
| tariff_plan             | category | 2        | 0.0%  |                  |
| status                  | category | 2        | 0.0%  |                  |
| age                     | dropped  | 5        | 0.0%  | you asked for it |
| customer_value          | number   | 2654     | 0.0%  |                  |

## Warnings

- 344 rows repeat the inputs of an earlier row. Training keeps copies on the same side of each split. Find out whether they are real repeats or an export mistake.
- Imbalanced target: the rarest class is 15.7% of rows. Accuracy would mislead; average precision is used for two classes and macro F1 for more.
- 15 sets of identical inputs have different targets. No model can separate them.

