#!/usr/bin/env python3
"""
Agglomerative hierarchical clustering.
"""
from sklearn import cluster
from sklearn import metrics
Apply_PCA = __import__('1-pca').Apply_PCA


def Agglomerative_Clustering(X, n_clusters, random_state, n_components,
                             use_pca_data=True):
    """
    Performs Agglomerative hierarchical clustering on tabular data.

    Agglomerative clustering starts with every sample in its own
    cluster and repeatedly merges the two closest clusters until
    n_clusters remain. Ward linkage merges the pair whose union adds
    the least within-cluster variance.

    Args:
        X: numpy.ndarray of shape (n_samples, n_features) containing
            the tabular data.
        n_clusters: Number of clusters.
        random_state: Seed used by the random number generator for
            reproducibility.
        n_components: Number of PCA components to reduce the data to.
            Used only if use_pca_data is True.
        use_pca_data: Whether to apply PCA to reduce dimensionality
            before clustering.

    Returns:
        model: The fitted scikit-learn AgglomerativeClustering instance.
        X_used: numpy.ndarray containing the data used for fitting,
            either PCA-reduced or original.
        score: Silhouette score of the clustering, or None if
            n_clusters is 1.
    """
    if use_pca_data:
        X_used, _ = Apply_PCA(X, n_components=n_components,
                              random_state=random_state)
    else:
        X_used = X

    model = cluster.AgglomerativeClustering(n_clusters=n_clusters,
                                            linkage='ward')
    model.fit(X_used)

    score = None
    if n_clusters > 1:
        score = metrics.silhouette_score(X_used, model.labels_)

    return model, X_used, score
