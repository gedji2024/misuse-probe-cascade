"""End-to-end check of the evaluation code on SIMULATED scores (not a result)."""

from __future__ import annotations

from misuse_probe_cascade.config import Config
from misuse_probe_cascade.evaluate import Evaluator, run_evaluation
from misuse_probe_cascade.pipeline import read_json
from misuse_probe_cascade.report import write_report


def test_locked_cascade_realises_budget_and_fpr_on_calibration(sim_cfg: Config) -> None:
    ev = Evaluator(sim_cfg)
    cal = ev.cal
    n = len(cal)
    assert int(ev.escalated(0.01, cal).sum()) == int(0.10 * n)
    assert int(ev.decide("cascade", 0.01, cal).sum()) == int(0.01 * n)
    assert int(ev.decide("expert", 0.01, cal).sum()) == int(0.01 * n)


def test_summary_is_consistent(sim_cfg: Config) -> None:
    s = run_evaluation(sim_cfg)
    prim = s["primary_fpr_1pct"]
    for row in prim.values():
        r = row["recall_heldout"]
        assert -1e-9 <= r["ci_lo"] <= r["rate"] + 1e-9 <= r["ci_hi"] + 2e-9 <= 1.0 + 3e-9
    # the cascade cannot beat its own escalation ceiling
    h1 = s["h1"]
    assert (
        prim["cascade"]["recall_heldout"]["rate"] <= h1["decomposition"]["escalation_recall_ceiling"] + 1e-12
    )
    # budget 100% equals the ensemble on all traffic
    last = s["cost_curve_fpr_1pct"][-1]
    assert last["budget"] == 1.0
    assert abs(last["recall_heldout"] - prim["ensemble_all"]["recall_heldout"]["rate"]) < 1e-12
    # simulated withheld-category probes lose recall on their category
    d = s["category_fpr_1pct"]["h2"]["D_macro_full_minus_withheld_heldout"]
    assert d["point"] > 0.05 and d["n_cells"] == 6
    assert (sim_cfg.results_dir / "summary.json").exists()


def test_report_writes_tables_and_figure(sim_cfg: Config) -> None:
    run_evaluation(sim_cfg)
    write_report(sim_cfg)
    assert (sim_cfg.results_dir / "tables" / "main.md").exists()
    assert (sim_cfg.results_dir / "figures" / "recall_vs_cost.png").exists()
    assert "cascade" in read_json(sim_cfg.results_dir / "summary.json")["primary_fpr_1pct"]
    text = (sim_cfg.root / "RESULTS.md").read_text(encoding="utf-8")
    assert "H1a" in text and "H3" in text and "@@" not in text
