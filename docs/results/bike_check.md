# Data report

- Rows: 17379
- Exact duplicate rows: 0
- Rows with repeated inputs: 0
- Target: cnt (regression): missing 0, min 1.000, median 142.00, max 977.00

## Columns

| column     | used as | distinct | empty | note |
|------------|---------|----------|-------|------|
| timestamp  | date    | 17379    | 0.0%  |      |
| season     | number  | 4        | 0.0%  |      |
| yr         | number  | 2        | 0.0%  |      |
| mnth       | number  | 12       | 0.0%  |      |
| hr         | number  | 24       | 0.0%  |      |
| holiday    | number  | 2        | 0.0%  |      |
| weekday    | number  | 7        | 0.0%  |      |
| workingday | number  | 2        | 0.0%  |      |
| weathersit | number  | 4        | 0.0%  |      |
| temp       | number  | 50       | 0.0%  |      |
| atemp      | number  | 65       | 0.0%  |      |
| hum        | number  | 89       | 0.0%  |      |
| windspeed  | number  | 30       | 0.0%  |      |
| casual     | number  | 322      | 0.0%  |      |
| registered | number  | 776      | 0.0%  |      |

## Warnings

- Possible leakage: the target can be computed exactly from a combination of number columns: casual, registered. Drop them if they are parts of the target.

