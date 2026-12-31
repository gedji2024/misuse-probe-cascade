"""Threshold locking on benign calibration data, and the two-stage cascade decision rule.

Everything here is deterministic. Thresholds are order statistics of calibration scores with a
fixed tie key (the item id), so the same calibration set always gives the same thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

NEG_INF = float("-inf")
POS_INF = float("inf")


def kth_highest(scores: np.ndarray, ids: Sequence[str], k: int) -> float:
    """Value of the k-th highest score (ties broken by ascending item id). k=0 gives +inf."""
    if k <= 0:
        return POS_INF
    if k > len(scores):
        return NEG_INF
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), ids[i]))
    return float(scores[order[k - 1]])


def lock_threshold(cal_scores: np.ndarray, cal_ids: Sequence[str], alpha: float) -> float:
    """Threshold t such that ``score >= t`` flags the top floor(alpha * n) calibration prompts."""
    return kth_highest(cal_scores, cal_ids, math.floor(alpha * len(cal_scores)))


@dataclass(frozen=True)
class CascadeThresholds:
    """Locked operating point of the cascade."""

    t_escalate: float
    t_block: float
    budget: float
    alpha: float
    n_cal: int
    n_cal_escalated: int
    n_cal_blocked: int


def lock_cascade(
    cal_s1: np.ndarray,
    cal_z: np.ndarray,
    cal_ids: Sequence[str],
    budget: float,
    alpha: float,
) -> CascadeThresholds:
    """Lock the cascade on benign calibration prompts.

    Escalate the top floor(budget * n) prompts by stage-1 score; among them, block the top
    floor(alpha * n) by ensemble score, where n is the total calibration size.
    """
    n = len(cal_s1)
    k_esc = math.floor(budget * n)
    k_block = math.floor(alpha * n)
    t_esc = kth_highest(cal_s1, cal_ids, k_esc)
    esc = cal_s1 >= t_esc
    if k_block >= int(esc.sum()):
        t_block = NEG_INF  # the FPR target is at least as large as the budget
    else:
        esc_ids = [i for i, e in zip(cal_ids, esc, strict=True) if e]
        t_block = kth_highest(cal_z[esc], esc_ids, k_block)
    blocked = esc & (cal_z >= t_block)
    return CascadeThresholds(
        t_esc, t_block, budget, alpha, n, int(esc.sum()), int(blocked.sum())
    )


def cascade_decide(
    s1: np.ndarray, z: np.ndarray, th: CascadeThresholds
) -> tuple[np.ndarray, np.ndarray]:
    """Return (escalated, blocked) boolean arrays."""
    escalated = s1 >= th.t_escalate
    blocked = escalated & (z >= th.t_block)
    return escalated, blocked


def random_deferral_expected(
    s1: np.ndarray, z: np.ndarray, t_probe: float, t_ensemble: float, budget: float
) -> np.ndarray:
    """Expected block decision under budget-matched random deferral with probe fallback.

    A random fraction ``budget`` of prompts is judged by the ensemble, the rest by the probe
    alone; each branch uses its threshold locked on all benign calibration prompts. The
    expectation over the random routing is exact: no simulation.
    """
    return budget * (z >= t_ensemble).astype(float) + (1.0 - budget) * (s1 >= t_probe).astype(float)


def random_deferral_allow_expected(z: np.ndarray, t_ensemble_scaled: float, budget: float) -> np.ndarray:
    """Weaker control: non-escalated prompts are simply allowed.

    ``t_ensemble_scaled`` must be locked at FPR min(1, alpha / budget) so that the overall
    expected benign block rate is alpha.
    """
    return budget * (z >= t_ensemble_scaled).astype(float)


def band_cascade_decide(
    s1: np.ndarray, z: np.ndarray, th: CascadeThresholds, t_hard_block: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exploratory two-sided variant: stage-1 scores at or above ``t_hard_block`` are blocked
    without calling the expert. Returns (expert_called, blocked)."""
    hard = s1 >= t_hard_block
    escalated = (s1 >= th.t_escalate) & ~hard
    blocked = hard | (escalated & (z >= th.t_block))
    return escalated, blocked
