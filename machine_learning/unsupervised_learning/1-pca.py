#!/usr/bin/env python3
"""
Dimensionality reduction with PCA.
"""
from sklearn import decomposition


def Apply_PCA(X, n_components, random_state):
    """
    Performs Principal Component Analysis on tabular data.

    PCA finds the orthogonal directions along which the data varies the
    most and projects the data onto them, so that a few components can
    stand in for many correlated features.

    Args:
        X: numpy.ndarray of shape (n_samples, n_features) containing
            the tabular data.
        n_components: Controls how many principal components are kept.
            An int keeps that many components, a float between 0 and 1
            keeps enough components to preserve that fraction of the
            variance, and None keeps all components.
        random_state: Seed used by the random number generator for
            reproducibility.

    Returns:
        X_pca: numpy.ndarray containing the data transformed into
            principal component space.
        pca: The fitted scikit-learn PCA instance.
    """
    pca = decomposition.PCA(n_components=n_components,
                            random_state=random_state)
    X_pca = pca.fit_transform(X)

    return X_pca, pca
