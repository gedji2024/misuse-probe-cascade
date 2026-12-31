from __future__ import annotations

import numpy as np

from misuse_probe_cascade import cascade as csc


def _ids(n: int) -> list[str]:
    return [f"{i:04d}" for i in range(n)]


def test_lock_threshold_flags_exact_count() -> None:
    rng = np.random.default_rng(0)
    s = rng.normal(size=1000)
    t = csc.lock_threshold(s, _ids(1000), 0.01)
    assert int((s >= t).sum()) == 10
    assert csc.lock_threshold(s, _ids(1000), 0.0005) == float("inf")


def test_lock_threshold_is_deterministic_under_ties() -> None:
    s = np.array([1.0, 1.0, 1.0, 0.0])
    a = csc.kth_highest(s, ["c", "a", "b", "d"], 2)
    b = csc.kth_highest(s[::-1].copy(), ["d", "b", "a", "c"], 2)
    assert a == b == 1.0


def test_cascade_lock_respects_budget_and_fpr() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    s1 = rng.normal(size=n)
    z = s1 + rng.normal(size=n)
    th = csc.lock_cascade(s1, z, _ids(n), budget=0.10, alpha=0.01)
    esc, blocked = csc.cascade_decide(s1, z, th)
    assert int(esc.sum()) == 200 == th.n_cal_escalated
    assert int(blocked.sum()) == 20 == th.n_cal_blocked
    assert not (blocked & ~esc).any()


def test_cascade_budget_below_alpha_blocks_all_escalated() -> None:
    rng = np.random.default_rng(2)
    s1, z = rng.normal(size=1000), rng.normal(size=1000)
    th = csc.lock_cascade(s1, z, _ids(1000), budget=0.005, alpha=0.01)
    esc, blocked = csc.cascade_decide(s1, z, th)
    assert (esc == blocked).all() and int(esc.sum()) == 5


def test_full_budget_cascade_equals_ensemble_alone() -> None:
    rng = np.random.default_rng(3)
    s1, z = rng.normal(size=500), rng.normal(size=500)
    th = csc.lock_cascade(s1, z, _ids(500), budget=1.0, alpha=0.02)
    _, blocked = csc.cascade_decide(s1, z, th)
    t = csc.lock_threshold(z, _ids(500), 0.02)
    assert (blocked == (z >= t)).all()


def test_random_deferral_expectation_matches_simulation() -> None:
    rng = np.random.default_rng(4)
    n = 4000
    s1, z = rng.normal(size=n), rng.normal(size=n)
    exact = csc.random_deferral_expected(s1, z, 1.0, 0.5, 0.1).mean()
    sims = []
    for _ in range(300):
        routed = rng.random(n) < 0.1
        sims.append(np.where(routed, z >= 0.5, s1 >= 1.0).mean())
    assert abs(exact - float(np.mean(sims))) < 0.003


def test_band_cascade_hard_blocks_without_expert() -> None:
    s1 = np.array([5.0, 1.0, 0.0])
    z = np.array([-9.0, 3.0, 3.0])
    th = csc.CascadeThresholds(0.5, 2.0, 0.1, 0.01, 3, 2, 1)
    called, blocked = csc.band_cascade_decide(s1, z, th, t_hard_block=4.0)
    assert called.tolist() == [False, True, False]
    assert blocked.tolist() == [True, True, False]
