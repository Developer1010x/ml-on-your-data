# Are there groups of customers?

**Unsupervised clustering.** Data: yearly spending of 440 clients of a wholesale distributor in Portugal
([source](../datasets.md)).

```bash
scripts/run_use_cases.sh customer_segments
```

Settings: [`use_cases/customer_segments.yaml`](../../use_cases/customer_segments.yaml). Full output:
[report](../results/customer_segments.md).

## Result

k-means with 2 groups. Silhouette 0.29, against 0.13 when the columns are shuffled. Stability 0.95.

| cluster | rows | fresh | milk | grocery | detergents and paper |
|---|---|---|---|---|---|
| 0 | 252 | 10,348 | 1,871 | 2,406 | 328 |
| 1 | 188 | 5,406 | 7,690 | 11,527 | 4,495 |

(medians) One group buys mostly fresh products. The other buys groceries, milk and cleaning products.

## An outside check

The data has a column that was kept out of the clustering: the sales channel (1 is hotels, restaurants and cafés;
2 is retail). `mlyd predict --keep channel` writes it next to the cluster number:

| | cluster 0 | cluster 1 |
|---|---|---|
| hotels, restaurants, cafés | 244 | 54 |
| retail | 8 | 134 |

So the clusters mostly rediscover the channel, with 62 exceptions among 440. That is reassuring, and a little
disappointing: the company already knew the channel.

## What to notice

- **0.29 is a weak separation.** The groups blend into each other. A client near the border could be in either.
- **More groups fall apart.** With 5 or more k-means clusters, stability drops to 0.64 or lower: resample the
  clients and you get different segments. A presentation with "8 customer personas" from this data would be fiction.
- **HDBSCAN sees it differently.** It calls 77% of the clients noise. Its silhouette of 0.54 only describes the rest.
- Spending is on a log scale (`log1p`). Without it, a few very large buyers would decide everything.
