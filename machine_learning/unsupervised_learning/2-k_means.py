#!/usr/bin/env python3
"""
K-Means clustering.
"""
from sklearn import cluster


def K_Means(X, n_clusters, random_state):
    """
    Creates and fits a K-Means clustering model on tabular data.

    K-Means partitions the samples into n_clusters groups by repeatedly
    assigning each sample to its nearest centroid and moving each
    centroid to the mean of the samples assigned to it.

    Args:
        X: numpy.ndarray of shape (n_samples, n_features) containing
            the tabular data.
        n_clusters: Number of clusters to find.
        random_state: Seed used by the random number generator for
            reproducibility.

    Returns:
        model: A scikit-learn KMeans instance fitted on X.
    """
    model = cluster.KMeans(n_clusters=n_clusters,
                           random_state=random_state)
    model.fit(X)

    return model
