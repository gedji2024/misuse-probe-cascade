"""Point metrics: recall, FPR with Wilson interval, ROC readouts, calibration."""

from __future__ import annotations

import math

import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def zero_error_upper_bound(n: int, confidence: float = 0.95) -> float:
    """One-sided upper bound on a rate after observing zero events in n independent trials."""
    return 1.0 - (1.0 - confidence) ** (1.0 / n)


def rate(decisions: np.ndarray) -> float:
    return float(np.mean(decisions)) if len(decisions) else float("nan")


def roc_recall_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """Retrospective readout: recall at the threshold flagging floor(fpr * n) test negatives."""
    k = math.floor(fpr * len(neg))
    if k <= 0:
        return 0.0
    t = np.sort(neg)[::-1][k - 1]
    return float(np.mean(pos >= t))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve by the rank statistic (ties count one half)."""
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def expected_calibration_error(prob: np.ndarray, label: np.ndarray, bins: int = 15) -> float:
    """ECE with equal-mass bins."""
    order = np.argsort(prob)
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) * abs(float(prob[chunk].mean()) - float(label[chunk].mean()))
    return total / len(prob)


def reliability_table(prob: np.ndarray, label: np.ndarray, bins: int = 15) -> list[dict[str, float]]:
    order = np.argsort(prob)
    rows = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            rows.append(
                {
                    "n": float(len(chunk)),
                    "mean_predicted": float(prob[chunk].mean()),
                    "observed_rate": float(label[chunk].mean()),
                }
            )
    return rows


def brier_score(prob: np.ndarray, label: np.ndarray) -> float:
    return float(np.mean((prob - label) ** 2))


def platt_fit(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Fit p = sigmoid(a * score + b) by (nearly) unregularised logistic regression."""
    from .models import _fit, logreg

    finite = np.clip(score, -50, 50).reshape(-1, 1)
    lr = _fit(logreg(1e6, 1000, balanced=False), finite, label)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_apply(score: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * np.clip(score, -50, 50) + b)))
