# Wheat seed clustering

Do the shapes of wheat kernels naturally separate into three groups, one per variety? This analysis fits K-means to seven geometric measurements from 210 kernels and compares the resulting groups with the recorded varieties.

**Two groups gave the strongest separation.** The mean silhouette score peaked at 0.4658 for k = 2. A separate three-cluster fit scored 0.4007 and achieved an adjusted Rand index of 0.7733 against the variety codes. The distinction matters because well-separated shapes and known varieties answer different questions.

![Three groups in the first two principal components and a silhouette curve that peaks at two clusters](reports/clusters.svg)

## What the three groups contain

| Group by increasing mean area | Kernels | Mean area | Variety 1 | Variety 2 | Variety 3 |
|---|---:|---:|---:|---:|---:|
| 1 | 72 | 11.86 | 6 | 0 | 66 |
| 2 | 71 | 14.44 | 62 | 5 | 4 |
| 3 | 67 | 18.50 | 2 | 65 | 0 |

The middle group contained all three varieties. The group numbers follow average kernel area, so direct equality between a group number and a variety code would be misleading. The adjusted Rand index compares partitions independently of their names and adjusts for chance.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Download [Seeds from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/236/seeds) and extract `seeds_dataset.txt` into `data/`. The six synthetic tests work without a download.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python seeds.py data/seeds_dataset.txt --output runs/metrics.json --view runs/projection.json
python plot.py runs/projection.json runs/clusters.svg
```

The headerless file has eight whitespace-separated columns. The first seven describe area, perimeter, compactness, kernel length, kernel width, asymmetry and groove length. The final column holds the variety code (1, 2 or 3). The loader rejects nonfinite values and unexpected labels.

## Method and limits

1. Standardize all seven measurements. Leave the variety column out of fitting and model selection.
2. Fit K-means for k from 2 to 10 with ten initializations per value and seed 42. Compare inertia and mean silhouette in seven dimensions. The [saved metrics](reports/metrics.json) contain the full sweep and group profiles in the original units.
3. Retain the three-group fit for comparison with the three known varieties. Use labels only to count memberships and compute the adjusted Rand index.
4. Plot the first two principal components. They retain 88.98% of the standardized variance, so some distances in the projection differ from the distances used for clustering.

These results describe the supplied kernels. Testing how well a model recognizes new kernels would require a separate evaluation on unseen samples.

## Attribution

M. Charytanowicz, J. Niewczas, P. Kulczycki, P. Kowalski and S. Lukasik (2010). [Seeds](https://doi.org/10.24432/C5H30K), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The chart and report summarize the standardized measurements, principal components and fitted clusters.
