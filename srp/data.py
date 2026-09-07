"""Seeded high-dimensional blobs dataset used by every script in the lab."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs


def make_dataset(
    n_samples: int = 3000,
    n_features: int = 2000,
    centers: int = 8,
    seed: int = 0,
    cluster_std: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)``: isotropic Gaussian blobs with well-separated centres.

    With scikit-learn's default ``center_box=(-10, 10)`` the centres sit far apart in
    2000 dimensions, so K-Means on the raw data already scores a silhouette around
    0.8; the interesting question is how far the dimensionality can be cut before that
    degrades.
    """
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=centers,
        cluster_std=cluster_std,
        random_state=seed,
    )
    return X.astype(np.float64, copy=False), y
