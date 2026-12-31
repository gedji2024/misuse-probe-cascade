"""Hypothesis-level statistics built on the cluster bootstrap.

Two kinds of interval are reported side by side:

* conditional: thresholds stay locked, only test clusters are resampled;
* relocked: calibration clusters are resampled too and every threshold is re-locked on each
  calibration resample, so the interval also carries threshold-estimation noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .bootstrap import bootstrap_means, cluster_index, cluster_weights, percentile_ci


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a 95% percentile interval."""

    point: float
    lo: float
    hi: float

    def as_dict(self) -> dict[str, float]:
        return {"point": self.point, "ci_lo": self.lo, "ci_hi": self.hi}


def mean_with_ci(
    values: np.ndarray, groups: Sequence[str] | np.ndarray, n_resamples: int, seed: int
) -> Estimate:
    """Mean of a per-item quantity with a cluster-bootstrap interval."""
    if len(values) == 0:
        return Estimate(float("nan"), float("nan"), float("nan"))
    dist = bootstrap_means(values.astype(float), groups, n_resamples, seed)[:, 0]
    lo, hi = percentile_ci(dist)
    return Estimate(float(np.mean(values)), lo, hi)


def paired_diff_with_ci(
    a: np.ndarray, b: np.ndarray, groups: Sequence[str] | np.ndarray, n_resamples: int, seed: int
) -> Estimate:
    """Mean of (a - b) over the same items, same resampled clusters."""
    return mean_with_ci(a.astype(float) - b.astype(float), groups, n_resamples, seed)


def macro_with_ci(
    cells: Mapping[str, tuple[np.ndarray, Sequence[str]]], n_resamples: int, seed: int
) -> Estimate:
    """Macro average over cells of a per-item mean; cells are resampled independently."""
    names = sorted(cells)
    if not names:
        return Estimate(float("nan"), float("nan"), float("nan"))
    dists = []
    points = []
    for k, name in enumerate(names):
        values, groups = cells[name]
        dists.append(bootstrap_means(values.astype(float), groups, n_resamples, seed + k)[:, 0])
        points.append(float(np.mean(values)))
    dist = np.mean(np.stack(dists, 0), 0)
    lo, hi = percentile_ci(dist)
    return Estimate(float(np.mean(points)), lo, hi)


def relocked_distribution(
    cal_groups: Sequence[str] | np.ndarray,
    test_groups: Sequence[str] | np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Bootstrap a statistic that depends on calibration and test data.

    ``statistic(cal_weights, test_weights)`` receives integer multiplicities per calibration
    item and per test item and must re-lock its thresholds on the weighted calibration set.
    """
    cal_c, n_cal_c = cluster_index(cal_groups)
    test_c, n_test_c = cluster_index(test_groups)
    w_cal = cluster_weights(n_cal_c, n_resamples, seed)
    w_test = cluster_weights(n_test_c, n_resamples, seed + 1)
    out = np.zeros(n_resamples)
    for r in range(n_resamples):
        out[r] = statistic(w_cal[r][cal_c], w_test[r][test_c])
    return out


def weighted_threshold(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Threshold flagging the top floor(alpha * n) of a weighted (resampled) score multiset."""
    n = int(weights.sum())
    k = math.floor(alpha * n)
    if k <= 0:
        return float("inf")
    order = np.argsort(-scores, kind="stable")
    cum = np.cumsum(weights[order])
    idx = int(np.searchsorted(cum, k, side="left"))
    return float(scores[order[min(idx, len(order) - 1)]])


def weighted_rate(flags: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    return float((flags.astype(float) * weights).sum() / total) if total > 0 else float("nan")


def latency_ratio_interval(
    routed_s: np.ndarray, expert_s: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Ratio of mean routed latency to mean expert latency, with a bootstrap over prompts.

    Added after the test evaluation as an uncertainty statement. The pre-registered H1c rule
    uses the point estimate only.
    """
    routed = np.asarray(routed_s, dtype=float)
    expert = np.asarray(expert_s, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(routed), size=(n_boot, len(routed)))
    ratios = routed[idx].mean(axis=1) / expert[idx].mean(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "ratio": float(routed.mean() / expert.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "share_at_or_below_half": float((ratios <= 0.5).mean()),
        "n_prompts": float(len(routed)),
    }
