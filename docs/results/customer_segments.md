# Model report

- Task: cluster
- Rows: train 440
- Chosen: kmeans k=2

## Verdict

kmeans k=2: silhouette 0.29, against 0.13 on average when the columns are shuffled; stability 0.95 (1 is identical on resampling). The grouping is repeatable and more separated than shuffled data. That is evidence of structure, not proof that these are natural or useful segments.

## What was compared

| model                | clusters | noise | silhouette | davies bouldin | smallest | stability |
|----------------------|----------|-------|------------|----------------|----------|-----------|
| kmeans k=2           | 2        | 0.000 | 0.290      | 1.352          | 188      | 0.949     |
| gaussian_mixture k=2 | 2        | 0.000 | 0.290      | 1.356          | 176      | 0.921     |
| kmeans k=3           | 3        | 0.000 | 0.259      | 1.344          | 81       | 0.834     |
| gaussian_mixture k=3 | 3        | 0.000 | 0.267      | 1.351          | 62       | 0.717     |
| kmeans k=4           | 4        | 0.000 | 0.188      | 1.567          | 66       | 0.780     |
| gaussian_mixture k=4 | 4        | 0.000 | 0.209      | 1.832          | 43       | 0.672     |
| kmeans k=5           | 5        | 0.000 | 0.195      | 1.502          | 55       | 0.641     |
| gaussian_mixture k=5 | 5        | 0.000 | 0.146      | 1.902          | 27       | 0.676     |
| kmeans k=6           | 6        | 0.000 | 0.193      | 1.420          | 20       | 0.578     |
| gaussian_mixture k=6 | 6        | 0.000 | 0.147      | 1.706          | 25       | 0.642     |
| kmeans k=7           | 7        | 0.000 | 0.190      | 1.445          | 26       | 0.644     |
| gaussian_mixture k=7 | 7        | 0.000 | 0.088      | 2.342          | 33       | 0.597     |
| kmeans k=8           | 8        | 0.000 | 0.201      | 1.374          | 18       | 0.487     |
| gaussian_mixture k=8 | 8        | 0.000 | 0.131      | 1.823          | 22       | 0.644     |
| hdbscan              | 2        | 0.770 | 0.543      | 0.691          | 49       | 0.743     |

## Typical row in each cluster

Medians for numbers, most common value for categories.

| cluster | rows | fresh   | milk   | grocery | frozen | detergents_paper | delicassen |
|---------|------|---------|--------|---------|--------|------------------|------------|
| 0       | 252  | 10347.5 | 1871.0 | 2406.0  | 2225.0 | 327.50           | 749.50     |
| 1       | 188  | 5406.5  | 7690.5 | 11527.0 | 1061.5 | 4495.0           | 1388.5     |

## Columns not used

channel (you asked for it); region (you asked for it)

## Notes

- HDBSCAN is compared but cannot be saved: scikit-learn's version cannot label new rows.

Seed 0. Settings, versions and column details are in meta.json.
