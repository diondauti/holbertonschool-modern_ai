# Unsupervised Learning

Python unsupervised learning project for the Holberton School Modern AI
curriculum.

## Description

This project works through unsupervised learning techniques with
`scikit-learn`, one small function per step, on tabular data that has
no labels to learn from.

## Requirements

- Ubuntu 20.04 LTS, Python 3.11
- `numpy` 2.0.2, `pandas` 2.2.2, `scikit-learn` 1.6.1,
  `matplotlib` 3.10.0, `seaborn` 0.13.2, `scipy` 1.16.0, `pillow` 11.3.0
- Code follows `pycodestyle` 2.14.0
- All files are executable and start with `#!/usr/bin/env python3`
- All modules and functions are documented
- Each task may only import the module its specification allows

## Tasks

| File               | Function                                   | Description                                                      |
| ------------------ | ------------------------------------------ | ---------------------------------------------------------------- |
| `0-standardize.py` | `Standardize(X)`                           | Rescales every feature to zero mean and unit variance            |
| `1-pca.py`         | `Apply_PCA(X, n_components, random_state)` | Projects the data onto its principal components, returns the PCA |
| `2-k_means.py`     | `K_Means(X, n_clusters, random_state)`     | Fits a K-Means model that groups the samples into clusters       |
| `3-optimal_k.py`   | `optimal_k(X, max_clusters, random_state)` | Scores each k from 2 up by inertia and silhouette to pick the k  |
| `4-agglomerative.py` | `Agglomerative_Clustering(X, n_clusters, ...)` | Ward-linkage hierarchical clustering, optionally after PCA |

## Usage

Each task has one or more matching `N-main*.py` scripts that exercise
it:

```bash
./0-main.py
./1-main_1.py
```
