# Unsupervised Learning

Python unsupervised learning project for the Holberton School Modern AI
curriculum.

## Description

Unsupervised learning looks for structure in data that has no labels:
there is no right answer to train against, only the samples themselves.
This project builds that process with `scikit-learn`, one small function
per step:

1. **Standardize** the features so they are comparable
2. **Reduce** the number of dimensions with PCA
3. **Cluster** the samples with K-Means
4. **Choose** the number of clusters with the elbow and silhouette
   methods
5. **Cluster again** with a different algorithm, agglomerative
   hierarchical clustering, and compare

Every task runs on the
[wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html):
178 wines, each described by 13 chemical measurements. The wines come
from three grape varieties, but that label is never given to any model.
It is used only at the end, to check what the models found on their own.

## Requirements

- Ubuntu 20.04 LTS, Python 3.11
- `numpy` 2.0.2, `pandas` 2.2.2, `scikit-learn` 1.6.1,
  `matplotlib` 3.10.0, `seaborn` 0.13.2, `scipy` 1.16.0, `pillow` 11.3.0
- Code follows `pycodestyle` 2.14.0
- All files are executable and start with `#!/usr/bin/env python3`
- All modules and functions are documented
- Each task may only import the modules its specification allows

## Tasks

| File                 | Function                                                                                 | Description                                                             |
| -------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `0-standardize.py`   | `Standardize(X)`                                                                         | Rescale every feature to zero mean and unit variance                    |
| `1-pca.py`           | `Apply_PCA(X, n_components, random_state)`                                               | Project the data onto its principal components and return the fitted PCA |
| `2-k_means.py`       | `K_Means(X, n_clusters, random_state)`                                                   | Fit a K-Means model that groups the samples into clusters               |
| `3-optimal_k.py`     | `optimal_k(X, max_clusters, random_state)`                                               | Score every k from 2 to `max_clusters` by inertia and silhouette        |
| `4-agglomerative.py` | `Agglomerative_Clustering(X, n_clusters, random_state, n_components, use_pca_data=True)` | Ward-linkage hierarchical clustering, optionally on PCA-reduced data    |

Later tasks reuse earlier ones: `3-optimal_k.py` calls `K_Means`, and
`4-agglomerative.py` calls `Apply_PCA`.

## What the results show

### Scale decides what a model sees

The 13 features are measured in very different units. `proline` runs
from 278 to 1680, while `hue` runs from 0.48 to 1.71.

![Feature distributions before and after standardization](images/0_standardization.png)

Left as it is, `proline` alone accounts for 99.8% of the total variance
in the data. Any method based on distance or variance would effectively
be looking at one feature and ignoring the other twelve. After
standardization (task 0) every feature has mean 0 and standard
deviation 1, and all thirteen count equally.

### Five components keep 80% of the information

PCA (task 1) replaces the 13 correlated features with new axes, ordered
by how much of the data's variance each one captures.

![Cumulative variance explained by the principal components](images/1_pca_variance.png)

| Components kept | Variance explained |
| --------------- | ------------------ |
| 1               | 36.2%              |
| 2               | 55.4%              |
| 3               | 66.5%              |
| 5               | 80.2%              |
| 8               | 92.0%              |
| 13              | 100%               |

Two components are enough to draw the data on a flat plot and still
show more than half of its variation. Asking for 80% of the variance
(`n_components=0.8`) keeps five components, less than half the original
thirteen.

### K-Means only works after standardizing

Task 2 runs K-Means with three clusters twice: once on the raw data and
once on the standardized data. Both results are drawn in two PCA
dimensions.

![K-Means clusters on raw and on standardized data](images/2_kmeans.png)

On the raw data the clusters are vertical slices. Component 1 is almost
entirely `proline`, so K-Means has simply cut the wines into low, medium
and high `proline`. On the standardized data three separate groups
appear.

Checking against the grape varieties the models never saw, with each
cluster paired to the variety it overlaps most:

| Data         | Wines grouped with their own variety |
| ------------ | ------------------------------------ |
| Raw          | 125 of 178 (70%)                     |
| Standardized | 172 of 178 (97%)                     |

The algorithm and its settings are identical in both rows. The only
difference is the preprocessing step.

### How many clusters: three

In real unsupervised work the number of groups is not known in advance.
Task 3 fits K-Means for every k from 2 to 10 and records two measures:

- **Inertia**: how far samples are from their cluster centre. It always
  falls as k grows, so the useful signal is the "elbow" where it stops
  falling quickly.
- **Silhouette score**: how much closer samples are to their own cluster
  than to the next nearest one. Higher is better.

![Elbow method and silhouette score for k from 2 to 10](images/3_optimal_k.png)

| k     | Inertia    | Silhouette |
| ----- | ---------- | ---------- |
| 2     | 1660.0     | 0.260      |
| **3** | **1277.9** | **0.285**  |
| 4     | 1187.1     | 0.232      |
| 5     | 1105.7     | 0.229      |
| 6     | 1043.8     | 0.194      |
| 8     | 944.5      | 0.203      |
| 10    | 871.8      | 0.133      |

Both methods point to **k = 3**. Inertia drops by 382 going from two
clusters to three, then by only 91 for the fourth, and the silhouette
score peaks at three. That matches the three grape varieties, found
without using them.

### A second algorithm agrees

Agglomerative clustering (task 4) works differently from K-Means. It
starts with every wine as its own cluster and repeatedly merges the two
closest clusters. The dendrogram records every merge, and the height of
each join is the distance between the two groups being merged.

![Dendrograms for PCA-reduced and original data](images/4_dendrogram.png)

The last two merges happen at distances of about 28 and 35. Below them
there is a wide gap with no merges at all, down to about 13. Cutting the
tree anywhere in that gap leaves three clusters, which is the same
answer the elbow and silhouette methods gave.

Silhouette scores, on the five-component PCA data and on all thirteen
standardized features:

| k     | PCA-reduced | Original  |
| ----- | ----------- | --------- |
| 2     | 0.323       | 0.267     |
| **3** | **0.347**   | **0.277** |
| 4     | 0.291       | 0.226     |

Three clusters score best in both columns. The PCA column is higher
throughout, but that does not mean PCA gave a better grouping: each
score is measured on the data its model was fitted on, and the PCA data
has had 20% of its variance removed. Checked against the grape
varieties at k = 3, the two versions are close: 163 of 178 wines grouped
with their own variety on PCA-reduced data, 165 on the original.

### Summary

| Method                           | Data             | Wines grouped with their own variety |
| -------------------------------- | ---------------- | ------------------------------------ |
| K-Means, k = 3                   | raw              | 125 of 178 (70%)                     |
| Agglomerative, k = 3             | 5 PCA components | 163 of 178 (92%)                     |
| Agglomerative, k = 3             | standardized     | 165 of 178 (93%)                     |
| **K-Means, k = 3**               | **standardized** | **172 of 178 (97%)**                 |

Two different algorithms and three different ways of choosing k all
arrive at three groups that closely match the real grape varieties. The
step that mattered most was the first one: without standardization,
K-Means drops from 97% to 70%.

All figures and numbers use `random_state=2`, as the test files do.
The variety comparison is an extra check made for this README; the task
files themselves never use the labels.

## Usage

Each task has one or more test files. Run them from this directory:

```bash
./1-main_1.py
```

| Task | Test file     | What it does                                                   |
| ---- | ------------- | -------------------------------------------------------------- |
| 0    | `0-main.py`   | Boxplots of the features before, then after, standardization   |
| 1    | `1-main_1.py` | Prints the shapes and variance ratios for all 13 components    |
| 1    | `1-main_2.py` | Plots the cumulative variance curve                            |
| 1    | `1-main_3.py` | Prints the shapes and variance ratios when keeping 80%         |
| 2    | `2-main_1.py` | Plots K-Means clusters on raw and standardized data, in 2D     |
| 2    | `2-main_2.py` | Plots K-Means clusters on standardized data, in 3D             |
| 3    | `3-main_1.py` | Plots the K-Means clustering for every k from 2 to 10          |
| 3    | `3-main_2.py` | Plots the elbow curve and the silhouette scores                |
| 4    | `4-main_1.py` | Plots agglomerative clusters for k = 2, 3, 4, with and without PCA |
| 4    | `4-main_2.py` | Plots the two dendrograms                                      |

Test files that plot open a window; close it to let the script finish.
`0-main.py` opens two windows, one after the other.
