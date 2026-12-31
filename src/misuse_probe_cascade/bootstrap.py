"""Cluster bootstrap. Clusters are the leakage groups; systems share the same resamples."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cluster_index(groups: Sequence[str] | np.ndarray) -> tuple[np.ndarray, int]:
    """Map group labels to dense cluster indices."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    return inv, len(uniq)


def cluster_weights(n_clusters: int, n_resamples: int, seed: int) -> np.ndarray:
    """Multinomial resampling counts, shape [n_resamples, n_clusters]."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_resamples)


def cluster_sums(values: np.ndarray, cluster: np.ndarray, n_clusters: int) -> np.ndarray:
    """Sum rows of ``values`` (shape [n] or [n, m]) inside each cluster."""
    v = values.reshape(len(values), -1).astype(float)
    out = np.zeros((n_clusters, v.shape[1]))
    np.add.at(out, cluster, v)
    return out


def bootstrap_means(
    values: np.ndarray, groups: Sequence[str] | np.ndarray, n_resamples: int, seed: int
) -> np.ndarray:
    """Bootstrap distribution of the mean of each column of ``values``.

    Returns an array of shape [n_resamples, m]. Columns are paired: every column is evaluated
    on the same resampled clusters.
    """
    cluster, n_clusters = cluster_index(groups)
    sums = cluster_sums(values, cluster, n_clusters)
    counts = np.bincount(cluster, minlength=n_clusters).astype(float)
    w = cluster_weights(n_clusters, n_resamples, seed)
    denom = w @ counts
    return (w @ sums) / denom[:, None]


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo = (1 - level) / 2
    return (float(np.nanquantile(samples, lo)), float(np.nanquantile(samples, 1 - lo)))


def weighted_kth_threshold(sorted_scores_desc: np.ndarray, weights_sorted: np.ndarray, k: int) -> float:
    """k-th highest score of a resampled multiset given per-item multiplicities.

    ``sorted_scores_desc`` are the original scores in descending order and ``weights_sorted``
    their multiplicities in the resample. k=0 gives +inf.
    """
    if k <= 0:
        return float("inf")
    cum = np.cumsum(weights_sorted)
    idx = int(np.searchsorted(cum, k, side="left"))
    if idx >= len(sorted_scores_desc):
        return float("-inf")
    return float(sorted_scores_desc[idx])
