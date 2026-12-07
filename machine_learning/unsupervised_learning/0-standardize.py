#!/usr/bin/env python3
"""
Feature standardization.
"""
from sklearn import preprocessing


def Standardize(X):
    """
    Standardizes tabular data.

    Each feature is rescaled to zero mean and unit variance, so that
    features measured on large scales do not dominate the distance and
    variance computations unsupervised methods rely on.

    Args:
        X: numpy.ndarray of shape (n_samples, n_features) containing
            the tabular data.

    Returns:
        X_scaled: numpy.ndarray with the same shape as X containing the
            standardized data.
    """
    scaler = preprocessing.StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled
