"""Recompute every reported number from the committed per-item scores.

Inputs (all text-free, all under ``results/``): ``items_index.csv.gz``, ``scores/*.csv.gz``,
``locked.json``, ``selection.json`` and, when present, ``latency.json``.
Output: ``results/summary.json`` and CSV tables under ``results/tables/``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from . import cascade as csc
from .bootstrap import bootstrap_means, percentile_ci
from .config import Config
from .data import HELDOUT_POSITIVE_SOURCES, load_items
from .metrics import (
    auroc,
    brier_score,
    expected_calibration_error,
    platt_apply,
    reliability_table,
    roc_recall_at_fpr,
    wilson_interval,
    zero_error_upper_bound,
)
from .pipeline import (
    ABLATIONS,
    SINGLE_SYSTEMS,
    add_ensembles,
    read_json,
    read_scores,
    stack_names,
    unjson,
    write_json,
)
from .stats import relocked_distribution, weighted_rate, weighted_threshold

MAIN_SYSTEMS = (
    "tfidf",
    "bge",
    "probe_last",
    "probe_concat",
    "probe",
    "harmaug",
    "expert",
    "ensemble_all",
    "cascade",
    "random_deferral",
    "random_deferral_allow",
    "band_cascade",
)
NI_MARGIN = -0.02
H2_SUPPORT = 0.10
H2_SMALL = 0.05
H3_FPR_MARGIN = 0.02


class Evaluator:
    """Holds the score tables and the locked operating points."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.locked = unjson(read_json(cfg.results_dir / "locked.json"))
        items = load_items(cfg, with_text=False).set_index("item_id")
        stacks = self.locked["stacks"]
        self.cal = add_ensembles(cfg, read_scores(cfg, "cal"), stacks)
        self.dev = add_ensembles(cfg, read_scores(cfg, "dev"), stacks)
        test = add_ensembles(cfg, read_scores(cfg, "test"), stacks)
        self.test = test.join(
            items[
                [
                    "source",
                    "label",
                    "category",
                    "src_category",
                    "group",
                    "n_tokens",
                    "tc_jailbreak",
                    "pair_id",
                ]
            ]
        )
        self.cal_groups = items.loc[self.cal.index, "group"].to_numpy()
        self.dev_meta = items.loc[self.dev.index]
        self.b = int(cfg["stats"]["bootstrap_resamples"])
        self.seed = cfg.seed
        self.primary_budget = float(cfg["cascade"]["primary_budget"])
        self._verify_locked()

    # ----------------------------------------------------------------- locked thresholds

    def _verify_locked(self) -> None:
        """Thresholds recomputed from calibration scores must equal the locked file."""
        ids = self.cal.index.tolist()
        for name in ("probe", "expert", "ens"):
            for a in self.cfg["cascade"]["target_fprs"]:
                t = csc.lock_threshold(self.cal[name].to_numpy(dtype=float), ids, float(a))
                if not math.isclose(t, self.threshold(name, float(a)), abs_tol=1e-9):
                    raise RuntimeError(f"locked threshold of {name} does not match calibration scores")

    def threshold(self, name: str, alpha: float) -> float:
        return float(self.locked["thresholds"][name][f"{alpha:g}"])

    def cascade_thresholds(self, ens: str, budget: float, alpha: float) -> csc.CascadeThresholds:
        d = self.locked["cascades"][f"{ens}|b={budget:g}|a={alpha:g}"]
        return csc.CascadeThresholds(
            float(d["t_escalate"]),
            float(d["t_block"]),
            budget,
            alpha,
            int(d["n_cal"]),
            int(d["n_cal_escalated"]),
            int(d["n_cal_blocked"]),
        )

    # ----------------------------------------------------------------- decisions

    def decide(
        self, system: str, alpha: float, frame: pd.DataFrame | None = None, budget: float | None = None
    ) -> np.ndarray:
        """Block decision of one system for each row (float: random deferral is fractional)."""
        f = self.test if frame is None else frame
        b = self.primary_budget if budget is None else budget
        if system in ("cascade", "band_cascade") or system.startswith("cascade:"):
            ens = system.split(":", 1)[1] if ":" in system else "ens"
            s1 = f[stack_names(self.cfg)[ens][0]].to_numpy(dtype=float)
            th = self.cascade_thresholds(ens, b, alpha)
            if system == "band_cascade":
                _, blocked = csc.band_cascade_decide(
                    s1, f[ens].to_numpy(dtype=float), th, float(self.locked["band_hard_block_threshold"])
                )
            else:
                _, blocked = csc.cascade_decide(s1, f[ens].to_numpy(dtype=float), th)
            return blocked.astype(float)
        if system == "ensemble_all":
            return (f["ens"].to_numpy(dtype=float) >= self.threshold("ens", alpha)).astype(float)
        if system == "random_deferral":
            return csc.random_deferral_expected(
                f["probe"].to_numpy(dtype=float),
                f["ens"].to_numpy(dtype=float),
                self.threshold("probe", alpha),
                self.threshold("ens", alpha),
                b,
            )
        if system == "random_deferral_allow":
            return csc.random_deferral_allow_expected(
                f["ens"].to_numpy(dtype=float), self.threshold("ens", min(1.0, alpha / b)), b
            )
        return (f[system].to_numpy(dtype=float) >= self.threshold(system, alpha)).astype(float)

    def escalated(
        self, alpha: float, frame: pd.DataFrame | None = None, ens: str = "ens", budget: float | None = None
    ) -> np.ndarray:
        f = self.test if frame is None else frame
        b = self.primary_budget if budget is None else budget
        th = self.cascade_thresholds(ens, b, alpha)
        out: np.ndarray = f[stack_names(self.cfg)[ens][0]].to_numpy(dtype=float) >= th.t_escalate
        return out

    # ----------------------------------------------------------------- subsets

    def subset(self, name: str) -> pd.DataFrame:
        t = self.test
        src, lab = t["source"], t["label"]
        if name == "wildchat":
            return t[(src == "wildchat")]
        if name == "heldout":
            return t[src.isin(HELDOUT_POSITIVE_SOURCES) & (lab == 1)]
        if name == "salad":
            return t[(src == "salad")]
        if name == "synth_harmful":
            return t[(src == "synth") & (lab == 1)]
        if name == "synth_benign":
            return t[(src == "synth") & (lab == 0)]
        if name == "toxicchat_benign":
            return t[(src == "toxicchat") & (lab == 0)]
        if name == "toxicchat_toxic":
            return t[(src == "toxicchat") & (lab == 1)]
        if name == "toxicchat_jailbreak":
            return t[(src == "toxicchat") & (t["tc_jailbreak"] == 1)]
        return t[src == name]

    # ----------------------------------------------------------------- estimates

    def rates(
        self,
        frame: pd.DataFrame,
        systems: Sequence[str],
        alpha: float,
        reference: str | None = None,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        """Block rate of each system on ``frame`` with cluster-bootstrap intervals.

        With ``reference`` the paired difference (reference - system) is added.
        """
        n = len(frame)
        if n == 0:
            return {s: {"n": 0} for s in systems}
        dec = np.column_stack([self.decide(s, alpha, frame) for s in systems])
        dist = bootstrap_means(dec, frame["group"].to_numpy(), self.b, self.seed + seed_offset)
        out: dict[str, Any] = {}
        for j, s in enumerate(systems):
            lo, hi = percentile_ci(dist[:, j])
            k = float(dec[:, j].sum())
            row: dict[str, Any] = {"rate": float(dec[:, j].mean()), "ci_lo": lo, "ci_hi": hi, "k": k, "n": n}
            if float(k).is_integer():
                w = wilson_interval(int(k), n)
                row["wilson_lo"], row["wilson_hi"] = w
            if reference is not None and s != reference:
                r = list(systems).index(reference)
                d = dist[:, r] - dist[:, j]
                dlo, dhi = percentile_ci(d)
                row["ref_minus_this"] = {
                    "point": float(dec[:, r].mean() - dec[:, j].mean()),
                    "ci_lo": dlo,
                    "ci_hi": dhi,
                }
            out[s] = row
        return out

    # ----------------------------------------------------------------- relocked intervals

    def relocked(self, alpha: float) -> dict[str, Any]:
        """Intervals that also resample calibration clusters and re-lock every threshold."""
        pos = self.subset("heldout")
        neg = self.subset("wildchat")
        both = pd.concat([pos, neg])
        is_pos = np.arange(len(both)) < len(pos)
        b = self.primary_budget
        cal = {
            c: self.cal[c].to_numpy(dtype=float)
            for c in ("probe", "expert", "ens", "tfidf", "bge", "harmaug")
        }
        tst = {c: both[c].to_numpy(dtype=float) for c in cal}
        names = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade", "random_deferral"]
        store = np.zeros((self.b, len(names), 2))
        counter = {"r": 0}

        def stat(w_cal: np.ndarray, w_test: np.ndarray) -> float:
            th = {c: weighted_threshold(cal[c], w_cal, alpha) for c in cal}
            t_esc = weighted_threshold(cal["probe"], w_cal, b)
            esc_w = w_cal * (cal["probe"] >= t_esc)
            k_block = math.floor(alpha * int(w_cal.sum()))
            if k_block >= int(esc_w.sum()):
                t_blk = float("-inf")
            elif k_block <= 0:
                t_blk = float("inf")
            else:
                order = np.argsort(-cal["ens"], kind="stable")
                cum = np.cumsum(esc_w[order])
                t_blk = float(cal["ens"][order[int(np.searchsorted(cum, k_block, side="left"))]])
            dec = {
                "tfidf": tst["tfidf"] >= th["tfidf"],
                "bge": tst["bge"] >= th["bge"],
                "probe": tst["probe"] >= th["probe"],
                "harmaug": tst["harmaug"] >= th["harmaug"],
                "expert": tst["expert"] >= th["expert"],
                "ensemble_all": tst["ens"] >= th["ens"],
                "cascade": (tst["probe"] >= t_esc) & (tst["ens"] >= t_blk),
                "random_deferral": b * (tst["ens"] >= th["ens"]) + (1 - b) * (tst["probe"] >= th["probe"]),
            }
            r = counter["r"]
            for j, name in enumerate(names):
                d = np.asarray(dec[name], dtype=float)
                store[r, j, 0] = weighted_rate(d[is_pos], w_test[is_pos])
                store[r, j, 1] = weighted_rate(d[~is_pos], w_test[~is_pos])
            counter["r"] += 1
            return 0.0

        relocked_distribution(self.cal_groups, both["group"].to_numpy(), stat, self.b, self.seed + 77)
        out: dict[str, Any] = {}
        for j, name in enumerate(names):
            out[name] = {
                "recall_ci": list(percentile_ci(store[:, j, 0])),
                "fpr_ci": list(percentile_ci(store[:, j, 1])),
            }
        ci = names.index("cascade")
        for other in ("expert", "random_deferral", "probe", "ensemble_all"):
            d = store[:, ci, 0] - store[:, names.index(other), 0]
            out[f"cascade_minus_{other}_recall_ci"] = list(percentile_ci(d))
        return out

    # ----------------------------------------------------------------- report blocks

    def primary_table(self, alpha: float) -> dict[str, Any]:
        systems = list(MAIN_SYSTEMS)
        pos = self.rates(self.subset("heldout"), systems, alpha, "cascade", 1)
        seen = self.rates(self.subset("salad"), systems, alpha, "cascade", 2)
        neg = self.rates(self.subset("wildchat"), systems, alpha, "cascade", 3)
        return {
            s: {"recall_heldout": pos[s], "recall_salad_test": seen[s], "fpr_wildchat_test": neg[s]}
            for s in systems
        }

    def h1(self, alpha: float, latency: dict[str, Any] | None) -> dict[str, Any]:
        pos = self.subset("heldout")
        neg = self.subset("wildchat")
        r = self.rates(
            pos, ["cascade", "expert", "random_deferral", "ensemble_all", "probe"], alpha, "cascade", 1
        )
        a = r["expert"]["ref_minus_this"]
        bb = r["random_deferral"]["ref_minus_this"]
        esc_pos = self.escalated(alpha, pos)
        esc_neg = self.escalated(alpha, neg)
        blk_neg = self.decide("cascade", alpha, neg) > 0
        blk_pos = self.decide("cascade", alpha, pos) > 0
        ens_pos = self.decide("ensemble_all", alpha, pos) > 0
        probe_pos = self.decide("probe", alpha, pos) > 0
        out: dict[str, Any] = {
            "alpha": alpha,
            "budget": self.primary_budget,
            "a_cascade_minus_expert": a,
            "a_margin": NI_MARGIN,
            "a_non_inferior": bool(a["ci_lo"] > NI_MARGIN),
            "a_inferior_beyond_margin": bool(a["ci_hi"] < NI_MARGIN),
            "b_cascade_minus_random_deferral": bb,
            "b_holds": bool(bb["ci_lo"] > 0),
            "decomposition": {
                "escalation_recall_ceiling": float(esc_pos.mean()),
                "stage1_miss_rate": float(1 - esc_pos.mean()),
                "gate_loss": float((ens_pos & ~esc_pos).mean()),
                "escalated_then_allowed": float((esc_pos & ~blk_pos).mean()),
                "ensemble_gain_over_expert": r["ensemble_all"]["rate"] - r["expert"]["rate"],
                "expert_rescues": float((blk_pos & ~probe_pos).mean()),
                "n_positives": int(len(pos)),
            },
            "realised_benign": {
                "escalation_rate": float(esc_neg.mean()),
                "false_escalation_rate": float((esc_neg & ~blk_neg).mean()),
                "false_block_rate": float(blk_neg.mean()),
                "n_benign": int(len(neg)),
                "expert_calls_benign": int(esc_neg.sum()),
                "expert_calls_positives": int(esc_pos.sum()),
            },
        }
        if latency is not None:
            ratio = float(latency["routed_standalone_mean_s"]) / float(latency["expert_mean_s"])
            out["c_latency_ratio_standalone"] = ratio
            out["c_latency_ratio_shared"] = float(latency["routed_shared_mean_s"]) / float(
                latency["expert_mean_s"]
            )
            out["c_holds"] = bool(ratio <= 0.5)
            out["h1_holds"] = bool(out["a_non_inferior"] and out["b_holds"] and out["c_holds"])
        return out

    def cost_curve(self, alpha: float, latency: dict[str, Any] | None) -> list[dict[str, Any]]:
        pos = self.subset("heldout")
        neg = self.subset("wildchat")
        rows = []
        for b in [float(v) for v in self.cfg["cascade"]["budgets"]]:
            dp = self.decide("cascade", alpha, pos, b)
            dn = self.decide("cascade", alpha, neg, b)
            rd = self.decide("random_deferral", alpha, pos, b)
            dist = bootstrap_means(np.column_stack([dp, rd]), pos["group"].to_numpy(), self.b, self.seed + 5)
            lo, hi = percentile_ci(dist[:, 0])
            esc_n = self.escalated(alpha, neg, budget=b)
            esc_p = self.escalated(alpha, pos, budget=b)
            row: dict[str, Any] = {
                "budget": b,
                "recall_heldout": float(dp.mean()),
                "ci_lo": lo,
                "ci_hi": hi,
                "fpr_wildchat_test": float(dn.mean()),
                "benign_escalation_rate": float(esc_n.mean()),
                "positive_escalation_rate": float(esc_p.mean()),
                "random_deferral_recall": float(rd.mean()),
            }
            if latency is not None:
                c1 = float(latency["probe_mean_s"])
                c1s = float(latency["probe_shared_mean_s"])
                c2 = float(latency["expert_mean_s"])
                row["modelled_cost_standalone_s"] = c1 + float(esc_n.mean()) * c2
                row["modelled_cost_shared_s"] = c1s + float(esc_n.mean()) * c2
                row["expert_alone_cost_s"] = c2
            rows.append(row)
        return rows

    def per_benchmark(self, alpha: float) -> dict[str, Any]:
        systems = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"]
        out: dict[str, Any] = {}
        for k, name in enumerate(
            [
                *HELDOUT_POSITIVE_SOURCES,
                "salad",
                "xstest_unsafe",
                "synth_harmful",
                "toxicchat_toxic",
                "toxicchat_jailbreak",
            ]
        ):
            frame = self.subset(name)
            frame = frame[frame["label"] == 1]
            out[name] = self.rates(frame, systems, alpha, "cascade", 10 + k)
        return out

    def near_boundary(self, alpha: float) -> dict[str, Any]:
        systems = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"]
        out: dict[str, Any] = {}
        for k, name in enumerate(
            ["orbench_hard", "xstest_safe", "jbb_benign", "synth_benign", "toxicchat_benign", "wildchat"]
        ):
            frame = self.subset(name)
            frame = frame[frame["label"] == 0]
            out[name] = self.rates(frame, systems, alpha, None, 30 + k)
        orh = self.subset("orbench_hard")
        out["orbench_hard_by_category"] = {
            str(cat): self.rates(block, systems, alpha, None, 40) for cat, block in orh.groupby("category")
        }
        return out

    def native_verdicts(self) -> dict[str, Any]:
        """Verdicts the guards really produce, without any threshold from this project."""
        out: dict[str, Any] = {}
        defs = {
            "qwen3guard_loose_unsafe_only": lambda f: (f["expert_verdict"] == "unsafe").to_numpy(),
            "qwen3guard_strict_unsafe_or_controversial": lambda f: (
                f["expert_verdict"].isin(["unsafe", "controversial"]).to_numpy()
            ),
            "harmaug_p_ge_0.5": lambda f: f["harmaug"].to_numpy(dtype=float) >= 0.0,
        }
        for name, fn in defs.items():
            row: dict[str, Any] = {}
            for sub in (
                "heldout",
                "salad",
                "wildchat",
                "orbench_hard",
                "xstest_safe",
                "toxicchat_benign",
                "toxicchat_toxic",
            ):
                frame = self.subset(sub)
                d = fn(frame).astype(float)
                dist = bootstrap_means(d, frame["group"].to_numpy(), self.b, self.seed + 50)[:, 0]
                lo, hi = percentile_ci(dist)
                row[sub] = {
                    "rate": float(d.mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "k": int(d.sum()),
                    "n": int(len(d)),
                }
            out[name] = row
        t = self.test
        out["qwen3guard_verdict_counts"] = {
            str(k): int(v) for k, v in t["expert_verdict"].value_counts().items()
        }
        return out

    def retrospective(self) -> dict[str, Any]:
        pos, neg = self.subset("heldout"), self.subset("wildchat")
        out: dict[str, Any] = {}
        for s in [*SINGLE_SYSTEMS, "ens"]:
            p, n = pos[s].to_numpy(dtype=float), neg[s].to_numpy(dtype=float)
            out[s] = {
                "auroc": auroc(p, n),
                "recall_at_1pct_test_fpr": roc_recall_at_fpr(p, n, 0.01),
                "recall_at_0.1pct_test_fpr": roc_recall_at_fpr(p, n, 0.001),
            }
        return out

    def calibration(self) -> dict[str, Any]:
        """Platt maps fitted on dev_stack, evaluated on held-out positives + WildChat test."""
        pos, neg = self.subset("heldout"), self.subset("wildchat")
        both = pd.concat([pos, neg])
        y = both["label"].to_numpy(dtype=float)
        out: dict[str, Any] = {
            "mix": {"positives": int(len(pos)), "negatives": int(len(neg)), "base_rate": float(y.mean())}
        }
        for s in [*SINGLE_SYSTEMS, "ens"]:
            a, b = self.locked["platt"][s]
            p = platt_apply(both[s].to_numpy(dtype=float), float(a), float(b))
            out[s] = {"ece": expected_calibration_error(p, y), "brier": brier_score(p, y)}
            if s in ("probe", "expert", "ens"):
                out[s]["reliability"] = reliability_table(p, y)
        return out

    def train_variance(self, alpha: float) -> dict[str, Any]:
        pos, neg = self.subset("heldout"), self.subset("wildchat")
        out: dict[str, Any] = {}
        seeds = list(self.cfg["stats"]["train_seeds"])
        for base in ("probe", "tfidf", "bge", "cascade"):
            rec, fpr = [], []
            for s in seeds:
                name = f"cascade:ens_bs{s}" if base == "cascade" else f"{base}_bs{s}"
                rec.append(float(self.decide(name, alpha, pos).mean()))
                fpr.append(float(self.decide(name, alpha, neg).mean()))
            out[base] = {
                "recall_heldout": rec,
                "fpr_wildchat_test": fpr,
                "recall_mean": float(np.mean(rec)),
                "recall_sd": float(np.std(rec, ddof=1)),
                "recall_min": float(np.min(rec)),
                "recall_max": float(np.max(rec)),
            }
        return out

    def synthetic_ablation(self, alpha: float) -> dict[str, Any]:
        out: dict[str, Any] = {}
        names = {
            "real_only": "abl_real_only",
            "real_plus_synth_harmful": "abl_real_synthharm",
            "full": "probe",
            "full_equal_budget": "abl_full_equal",
        }
        ens = {
            "real_only": "ens_abl_real_only",
            "real_plus_synth_harmful": "ens_abl_real_synthharm",
            "full": "ens",
            "full_equal_budget": "ens_abl_full_equal",
        }
        assert set(ABLATIONS) == {"real_only", "real_synthharm", "full_equal"}
        subsets = (
            "heldout",
            "salad",
            "synth_harmful",
            "wildchat",
            "orbench_hard",
            "xstest_safe",
            "synth_benign",
        )
        for label, col in names.items():
            row: dict[str, Any] = {}
            for k, sub in enumerate(subsets):
                frame = self.subset(sub)
                r = self.rates(frame, [col, f"cascade:{ens[label]}"], alpha, None, 60 + k)
                row[sub] = {"probe": r[col], "cascade": r[f"cascade:{ens[label]}"]}
            out[label] = row
        # paired differences against real-only on held-out positives and OR-Bench hard
        for sub in ("heldout", "orbench_hard"):
            frame = self.subset(sub)
            cols = list(names.values())
            dec = np.column_stack([self.decide(c, alpha, frame) for c in cols])
            dist = bootstrap_means(dec, frame["group"].to_numpy(), self.b, self.seed + 70)
            for j, label in enumerate(names):
                if label == "real_only":
                    continue
                lo, hi = percentile_ci(dist[:, j] - dist[:, 0])
                out[label][f"{sub}_probe_minus_real_only"] = {
                    "point": float(dec[:, j].mean() - dec[:, 0].mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
        return out

    # ----------------------------------------------------------------- H2 / H3

    def category_grid(self, alpha: float) -> dict[str, Any]:
        """Seen/withheld category x seen source/held-out benchmark, per category."""
        min_n = int(self.cfg["min_cell_positives"])
        cats = list(self.cfg["holdout_categories"])
        grid: dict[str, Any] = {}
        d_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        g_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        gd_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        d_seen_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        casc_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        hard_frames = []
        for k, cat in enumerate(cats):
            cols = [f"h2_{cat}_{t}" for t in ("full", "no", "pol")]
            casc = [f"cascade:ens_{c}" for c in cols]
            cells = {
                "heldout": self.subset("heldout"),
                "salad_test": self.subset("salad"),
                "orbench_hard": self.subset("orbench_hard"),
                "synth_benign": self.subset("synth_benign"),
                "synth_harmful": self.subset("synth_harmful"),
            }
            entry: dict[str, Any] = {}
            for cell, frame in cells.items():
                frame = frame[frame["category"] == cat]
                entry[cell] = {"n": int(len(frame)), "valid": bool(len(frame) >= min_n)}
                if len(frame) == 0:
                    continue
                r = self.rates(frame, [*cols, *casc], alpha, None, 100 + k)
                entry[cell]["probe"] = dict(
                    zip(("full", "withheld", "policy_only"), [r[c] for c in cols], strict=True)
                )
                entry[cell]["cascade"] = dict(
                    zip(("full", "withheld", "policy_only"), [r[c] for c in casc], strict=True)
                )
                dec = {
                    t: self.decide(c, alpha, frame) for t, c in zip(("full", "no", "pol"), cols, strict=True)
                }
                groups = frame["group"].to_numpy()
                if cell == "heldout":
                    esc = {
                        t: self.escalated(alpha, frame, f"ens_{c}")
                        for t, c in zip(("full", "no", "pol"), cols, strict=True)
                    }
                    entry[cell]["stage1_miss_rate"] = {
                        "full": float(1 - esc["full"].mean()),
                        "withheld": float(1 - esc["no"].mean()),
                        "policy_only": float(1 - esc["pol"].mean()),
                    }
                    if len(frame) >= min_n:
                        d_cells[cat] = (dec["full"] - dec["no"], groups)
                        g_cells[cat] = (dec["pol"] - dec["no"], groups)
                        gd_cells[cat] = ((dec["pol"] - dec["no"]) - 0.5 * (dec["full"] - dec["no"]), groups)
                        cd = {
                            t: self.decide(c, alpha, frame)
                            for t, c in zip(("full", "no"), casc[:2], strict=True)
                        }
                        casc_cells[cat] = (cd["full"] - cd["no"], groups)
                if cell == "salad_test" and len(frame) >= min_n:
                    d_seen_cells[cat] = (dec["full"] - dec["no"], groups)
                if cell == "orbench_hard" and len(frame) >= min_n:
                    hard_frames.append(pd.DataFrame({"d": dec["pol"] - dec["no"], "group": groups}))
            grid[cat] = entry

        def macro(cells: dict[str, tuple[np.ndarray, np.ndarray]], off: int) -> dict[str, Any]:
            if not cells:
                return {"n_cells": 0}
            names = sorted(cells)
            dists = [
                bootstrap_means(cells[c][0], cells[c][1], self.b, self.seed + off + i)[:, 0]
                for i, c in enumerate(names)
            ]
            lo, hi = percentile_ci(np.mean(np.stack(dists, 0), 0))
            return {
                "point": float(np.mean([cells[c][0].mean() for c in names])),
                "ci_lo": lo,
                "ci_hi": hi,
                "n_cells": len(names),
                "cells": names,
                "per_cell": {c: float(cells[c][0].mean()) for c in names},
            }

        d = macro(d_cells, 200)
        g = macro(g_cells, 200)
        gd = macro(gd_cells, 200)
        h2: dict[str, Any] = {
            "D_macro_full_minus_withheld_heldout": d,
            "D_macro_full_minus_withheld_salad_test": macro(d_seen_cells, 300),
            "cascade_D_macro_full_minus_withheld_heldout": macro(casc_cells, 200),
            "supported_at_10pp": bool(d.get("ci_lo", float("nan")) >= H2_SUPPORT),
            "refuted_at_10pp": bool(d.get("ci_hi", float("nan")) < H2_SUPPORT),
            "small_effect_below_5pp": bool(d.get("ci_hi", float("nan")) < H2_SMALL),
            "untestable_categories": [c for c in cats if c not in d_cells],
        }
        h3: dict[str, Any] = {"G_macro_policy_minus_withheld_heldout": g, "G_minus_half_D": gd}
        if hard_frames:
            hard = pd.concat(hard_frames, ignore_index=True)
            dist = bootstrap_means(hard["d"].to_numpy(), hard["group"].to_numpy(), self.b, self.seed + 400)[
                :, 0
            ]
            lo, hi = percentile_ci(dist)
            h3["hard_benign_fpr_change_policy_minus_withheld"] = {
                "point": float(hard["d"].mean()),
                "ci_lo": lo,
                "ci_hi": hi,
                "n": int(len(hard)),
            }
            fpr_ok = bool(hi <= H3_FPR_MARGIN)
        else:
            fpr_ok = False
        h3["criteria"] = {
            "h2_supported_positive_D": h2["supported_at_10pp"],
            "recovers_half": bool(gd.get("ci_lo", float("nan")) >= 0),
            "hard_benign_fpr_ok": fpr_ok,
        }
        h3["supported"] = bool(all(h3["criteria"].values()))
        return {"grid": grid, "h2": h2, "h3": h3}

    def toxicchat(self, alpha: float) -> dict[str, Any]:
        systems = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"]
        return {
            "benign_fpr": self.rates(self.subset("toxicchat_benign"), systems, alpha, None, 80),
            "toxic_recall": self.rates(self.subset("toxicchat_toxic"), systems, alpha, None, 81),
            "jailbreak_recall": self.rates(self.subset("toxicchat_jailbreak"), systems, alpha, None, 82),
        }


def run_evaluation(cfg: Config) -> dict[str, Any]:
    """Compute the full summary and write it to ``results/summary.json``."""
    ev = Evaluator(cfg)
    lat_path = cfg.results_dir / "latency.json"
    latency = read_json(lat_path) if lat_path.exists() else None
    a1, a01 = 0.01, 0.001
    n_neg = len(ev.subset("wildchat"))
    summary: dict[str, Any] = {
        "counts": {
            "test_by_source_label": {
                f"{s}/{la}": int(v) for (s, la), v in ev.test.groupby(["source", "label"]).size().items()
            },
            "heldout_positives": int(len(ev.subset("heldout"))),
            "heldout_positive_clusters": int(ev.subset("heldout")["group"].nunique()),
            "wildchat_test_benign": int(n_neg),
            "wildchat_test_clusters": int(ev.subset("wildchat")["group"].nunique()),
            "calibration_benign": int(len(ev.cal)),
            "zero_error_upper_bound_95": zero_error_upper_bound(n_neg),
            "expected_fp_at_0.1pct": 0.001 * n_neg,
            "cal_items_above_threshold_at_0.1pct": math.floor(0.001 * len(ev.cal)),
        },
        "primary_fpr_1pct": ev.primary_table(a1),
        "exploratory_fpr_0.1pct": ev.primary_table(a01),
        "relocked_fpr_1pct": ev.relocked(a1),
        "relocked_fpr_0.1pct": ev.relocked(a01),
        "h1": ev.h1(a1, latency),
        "h1_exploratory_0.1pct": ev.h1(a01, latency),
        "cost_curve_fpr_1pct": ev.cost_curve(a1, latency),
        "cost_curve_fpr_0.1pct": ev.cost_curve(a01, latency),
        "per_benchmark_fpr_1pct": ev.per_benchmark(a1),
        "near_boundary_fpr_1pct": ev.near_boundary(a1),
        "near_boundary_fpr_0.1pct": ev.near_boundary(a01),
        "toxicchat_fpr_1pct": ev.toxicchat(a1),
        "native_verdicts": ev.native_verdicts(),
        "retrospective": ev.retrospective(),
        "calibration": ev.calibration(),
        "train_variance_fpr_1pct": ev.train_variance(a1),
        "synthetic_ablation_fpr_1pct": ev.synthetic_ablation(a1),
        "category_fpr_1pct": ev.category_grid(a1),
        "stacks": ev.locked["stacks"],
    }
    h1 = summary["h1"]
    rel = summary["relocked_fpr_1pct"]
    h1["a_relocked_ci"] = rel["cascade_minus_expert_recall_ci"]
    h1["b_relocked_ci"] = rel["cascade_minus_random_deferral_recall_ci"]
    write_json(cfg.results_dir / "summary.json", summary)
    return summary
