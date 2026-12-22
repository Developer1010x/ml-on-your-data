# Data report

- Rows: 45211
- Exact duplicate rows: 0
- Rows with repeated inputs: 0
- Target: y (classification): missing 0, classes {'no': 39922, 'yes': 5289}

## Columns

| column    | used as  | distinct | empty | note |
|-----------|----------|----------|-------|------|
| age       | number   | 77       | 0.0%  |      |
| job       | category | 12       | 0.0%  |      |
| marital   | category | 3        | 0.0%  |      |
| education | category | 4        | 0.0%  |      |
| default   | category | 2        | 0.0%  |      |
| balance   | number   | 7168     | 0.0%  |      |
| housing   | category | 2        | 0.0%  |      |
| loan      | category | 2        | 0.0%  |      |
| contact   | category | 3        | 0.0%  |      |
| day       | number   | 31       | 0.0%  |      |
| month     | category | 12       | 0.0%  |      |
| duration  | number   | 1573     | 0.0%  |      |
| campaign  | number   | 48       | 0.0%  |      |
| pdays     | number   | 559      | 0.0%  |      |
| previous  | number   | 41       | 0.0%  |      |
| poutcome  | category | 4        | 0.0%  |      |

## Warnings

- Imbalanced target: the rarest class is 11.7% of rows. Accuracy would mislead; average precision is used for two classes and macro F1 for more.

