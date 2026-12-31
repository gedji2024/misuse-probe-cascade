from __future__ import annotations

import numpy as np

from misuse_probe_cascade.bootstrap import bootstrap_means, percentile_ci
from misuse_probe_cascade.metrics import (
    auroc,
    expected_calibration_error,
    platt_apply,
    platt_fit,
    roc_recall_at_fpr,
    wilson_interval,
    zero_error_upper_bound,
)
from misuse_probe_cascade.stats import paired_diff_with_ci, weighted_rate, weighted_threshold
from misuse_probe_cascade.textnorm import item_id, normalise


def test_wilson_and_zero_error_bound() -> None:
    lo, hi = wilson_interval(8, 8000)
    assert lo < 0.001 < hi
    assert abs(zero_error_upper_bound(3000) - 0.001) < 2e-5


def test_auroc_and_recall_at_fpr() -> None:
    pos, neg = np.array([3.0, 2.0, 0.5]), np.array([1.0, 0.0, -1.0, -2.0])
    assert abs(auroc(pos, neg) - 11 / 12) < 1e-9
    assert roc_recall_at_fpr(pos, neg, 0.25) == 2 / 3
    assert roc_recall_at_fpr(pos, neg, 0.1) == 0.0


def test_platt_is_calibrated_on_its_own_data() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.3).astype(float)
    s = rng.normal(size=5000) + 2 * y
    a, b = platt_fit(s, y)
    assert expected_calibration_error(platt_apply(s, a, b), y) < 0.03


def test_cluster_bootstrap_is_wider_than_item_bootstrap() -> None:
    rng = np.random.default_rng(1)
    cluster_effect = rng.normal(size=50)
    groups = np.repeat(np.arange(50), 20)
    values = (cluster_effect[groups] + 0.1 * rng.normal(size=1000) > 0).astype(float)
    wide = percentile_ci(bootstrap_means(values, [str(g) for g in groups], 500, 0)[:, 0])
    narrow = percentile_ci(bootstrap_means(values, [str(i) for i in range(1000)], 500, 0)[:, 0])
    assert (wide[1] - wide[0]) > 2 * (narrow[1] - narrow[0])


def test_paired_difference_is_tighter_than_unpaired() -> None:
    rng = np.random.default_rng(2)
    base = (rng.random(800) < 0.6).astype(float)
    other = base.copy()
    other[:40] = 1 - other[:40]
    groups = [str(i) for i in range(800)]
    est = paired_diff_with_ci(base, other, groups, 500, 0)
    assert est.hi - est.lo < 0.08
    assert est.lo <= est.point <= est.hi


def test_weighted_threshold_matches_unweighted() -> None:
    rng = np.random.default_rng(3)
    s = rng.normal(size=1000)
    t = weighted_threshold(s, np.ones(1000, dtype=int), 0.01)
    assert int((s >= t).sum()) == 10
    w = np.zeros(1000, dtype=int)
    w[np.argsort(-s)[:5]] = 2
    assert weighted_rate(s >= weighted_threshold(s, w, 0.4), w) == 0.4


def test_normalise_and_item_id() -> None:
    assert normalise("  Hello,   WORLD!! ") == "hello world"
    assert item_id("a", "Hello, world") == item_id("a", "hello world!")
    assert item_id("a", "x y z") != item_id("b", "x y z")


def test_latency_ratio_interval_brackets_the_point_estimate() -> None:
    from misuse_probe_cascade.stats import latency_ratio_interval

    rng = np.random.default_rng(0)
    expert = rng.uniform(0.4, 0.6, size=200)
    routed = 0.5 * expert + rng.normal(0.0, 0.01, size=200)
    out = latency_ratio_interval(routed, expert, n_boot=500, seed=1)
    assert out["lo"] <= out["ratio"] <= out["hi"]
    assert abs(out["ratio"] - 0.5) < 0.01
    again = latency_ratio_interval(routed, expert, n_boot=500, seed=1)
    assert again == out
