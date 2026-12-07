#!/usr/bin/env python3
"""
Choosing the optimal number of clusters for K-Means.
"""
from sklearn import metrics
K_Means = __import__('2-k_means').K_Means


def optimal_k(X, max_clusters, random_state):
    """
    Evaluates K-Means clustering quality across numbers of clusters.

    A K-Means model is fitted for every number of clusters between 2
    and max_clusters, inclusive. Its inertia, the sum of squared
    distances between each sample and its centroid, feeds the elbow
    method, and its silhouette score measures how cohesive and well
    separated the clusters are.

    Args:
        X: numpy.ndarray of shape (n_samples, n_features) containing
            the tabular data.
        max_clusters: Maximum number of clusters to evaluate (>= 2).
        random_state: Seed used by the random number generator for
            reproducibility.

    Returns:
        ks: List of the evaluated cluster numbers.
        inertia_values: List of the inertia for each cluster number.
        silhouette_values: List of the silhouette score for each
            cluster number.
    """
    ks = []
    inertia_values = []
    silhouette_values = []

    for k in range(2, max_clusters + 1):
        model = K_Means(X, n_clusters=k, random_state=random_state)
        score = metrics.silhouette_score(X, model.labels_)

        ks.append(k)
        inertia_values.append(model.inertia_)
        silhouette_values.append(score)

    return ks, inertia_values, silhouette_values
