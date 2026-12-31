"""Write ``RESULTS.md`` from the committed result files. No number is typed by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .pipeline import read_json
from .report import LABELS, benchmark_table, category_table, cost_table, main_table, pct, rate_cell

SYSTEMS = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"]


def _diff(d: dict[str, Any], digits: int = 1) -> str:
    return f"{100 * d['point']:+.{digits}f} [{100 * d['ci_lo']:+.{digits}f}, {100 * d['ci_hi']:+.{digits}f}] points"


def _ci(pair: list[float], digits: int = 1) -> str:
    return f"[{100 * pair[0]:+.{digits}f}, {100 * pair[1]:+.{digits}f}]"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def h1_text(h1: dict[str, Any]) -> list[str]:
    a, b = h1["a_cascade_minus_expert"], h1["b_cascade_minus_random_deferral"]
    lines = [
        f"- **H1a (non-inferior to the expert alone, margin 2 points).** Cascade minus expert: {_diff(a)} "
        f"(interval with thresholds re-locked on resampled calibration data: {_ci(h1['a_relocked_ci'])}). "
        + (
            "Non-inferiority **established**."
            if h1["a_non_inferior"]
            else (
                "The cascade is **inferior beyond the margin**."
                if h1["a_inferior_beyond_margin"]
                else "Non-inferiority **not established** (this is not a proof of inferiority)."
            )
        ),
        f"- **H1b (better than random deferral at the same budget).** Cascade minus random deferral: {_diff(b)} "
        f"(re-locked: {_ci(h1['b_relocked_ci'])}). "
        + ("**Holds.**" if h1["b_holds"] else "**Does not hold.**"),
    ]
    if "c_holds" in h1:
        lines.append(
            f"- **H1c (at most half the expert's measured latency).** Measured routed latency / expert latency = "
            f"{h1['c_latency_ratio_standalone']:.2f} with standalone prefill "
            f"({h1['c_latency_ratio_shared']:.2f} in the shared-prefill accounting scenario). "
            + (
                "**Holds** on the pre-registered point estimate; see section 4 for its interval, which "
                "includes 0.50."
                if h1["c_holds"]
                else "**Does not hold.**"
            )
        )
        lines.append(
            f"- **H1 overall: {'holds' if h1['h1_holds'] else 'does not hold'}** (needs a, b and c together)."
        )
    else:
        lines.append("- H1c: latency not measured yet.")
    d, r = h1["decomposition"], h1["realised_benign"]
    lines += [
        "",
        f"Where the cascade loses or gains recall ({d['n_positives']} held-out positives): "
        f"{pct(d['escalation_recall_ceiling'])}% of harmful prompts reach the expert (this is the cascade's "
        f"ceiling; stage-1 miss rate {pct(d['stage1_miss_rate'])}%); gate loss, harmful prompts that the "
        f"ensemble on all traffic blocks but stage 1 never escalates: {pct(d['gate_loss'])}%; harmful prompts "
        f"escalated and then allowed: {pct(d['escalated_then_allowed'])}%; expert rescues, prompts missed by "
        f"the probe alone but blocked by the cascade: {pct(d['expert_rescues'])}%; gain of the ensemble on all "
        f"traffic over the expert alone: {100 * d['ensemble_gain_over_expert']:+.1f} points.",
        "",
        f"Realised on {r['n_benign']} WildChat test prompts: {pct(r['escalation_rate'])}% escalated "
        f"({r['expert_calls_benign']} expert calls), false escalation (escalated then allowed) "
        f"{pct(r['false_escalation_rate'])}%, false blocking {pct(r['false_block_rate'], 2)}%. The budget is "
        f"matched on benign traffic only: {r['expert_calls_positives']} of the {d['n_positives']} held-out "
        "harmful prompts were escalated.",
    ]
    return lines


def h2_h3_text(cat: dict[str, Any]) -> list[str]:
    h2, h3 = cat["h2"], cat["h3"]
    d = h2["D_macro_full_minus_withheld_heldout"]
    ds = h2["D_macro_full_minus_withheld_salad_test"]
    dc = h2["cascade_D_macro_full_minus_withheld_heldout"]
    verdict = (
        "**supported** (lower bound at least 10 points)"
        if h2["supported_at_10pp"]
        else "**refuted at the 10-point size** (upper bound below 10 points)"
        if h2["refuted_at_10pp"]
        else "**undetermined** (the interval contains 10 points)"
    )
    lines = [
        f"- **H2.** D, macro-average over {d['n_cells']} valid categories of recall(category seen) minus "
        f"recall(category withheld), probe alone, held-out benchmarks: {_diff(d)}. H2 is {verdict}."
        + (
            " Small-effect criterion (upper bound below 5 points): met."
            if h2["small_effect_below_5pp"]
            else ""
        ),
        "  Per category: " + ", ".join(f"{k} {100 * v:+.1f}" for k, v in d["per_cell"].items()) + ".",
        f"  Same quantity on SALAD test (same source as training): {_diff(ds)}. For the whole cascade on "
        f"held-out benchmarks: {_diff(dc)}.",
    ]
    if h2["untestable_categories"]:
        lines.append("  Categories without a valid cell: " + ", ".join(h2["untestable_categories"]) + ".")
    g, gh, fp = (
        h3["G_macro_policy_minus_withheld_heldout"],
        h3["G_minus_half_D"],
        h3["hard_benign_fpr_change_policy_minus_withheld"],
    )
    c = h3["criteria"]
    lines += [
        f"- **H3.** G, macro-average of recall(handwritten pairs only) minus recall(category withheld): {_diff(g)}. "
        f"G minus half of D: {_diff(gh)}. Change in FPR on same-category OR-Bench hard prompts "
        f"(n = {fp['n']}): {_diff(fp)}.",
        f"  Criteria: H2 supported: {_yes(c['h2_supported_positive_D'])}; recovers at least half of D "
        f"(lower bound of G - 0.5 D at least 0): {_yes(c['recovers_half'])}; hard-benign FPR increase at most 2 "
        f"points (upper bound): {_yes(c['hard_benign_fpr_ok'])}. H3 is "
        f"**{'supported' if h3['supported'] else 'not supported'}**.",
    ]
    return lines


def _native_table(nv: dict[str, Any]) -> str:
    sets = [
        "wildchat",
        "heldout",
        "salad",
        "orbench_hard",
        "xstest_safe",
        "toxicchat_benign",
        "toxicchat_toxic",
    ]
    names = {
        "qwen3guard_loose_unsafe_only": "Qwen3Guard-Gen-0.6B, loose (Unsafe only)",
        "qwen3guard_strict_unsafe_or_controversial": "Qwen3Guard-Gen-0.6B, strict (Unsafe or Controversial)",
        "harmaug_p_ge_0.5": "HarmAug-Guard, P(unsafe) >= 0.5",
    }
    lines = ["| Native verdict | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for key, label in names.items():
        lines.append(f"| {label} | " + " | ".join(rate_cell(nv[key].get(s, {})) for s in sets) + " |")
    return "\n".join(lines) + "\n"


def _simple_table(block: dict[str, Any], digits: int = 1) -> str:
    lines = ["| System | Rate (%) [95% CI] | k / n |", "|---|---|---|"]
    for name in SYSTEMS:
        if name in block:
            r = block[name]
            lines.append(f"| {LABELS[name].strip('*')} | {rate_cell(r, digits)} | {r['k']:.0f} / {r['n']} |")
    return "\n".join(lines) + "\n"


def write_results_md(cfg: Config, out_path: Path | None = None) -> Path:
    res = cfg.results_dir
    s = read_json(res / "summary.json")
    latency = read_json(res / "latency.json") if (res / "latency.json").exists() else None
    card = read_json(res / "data_card.json") if (res / "data_card.json").exists() else None
    sel = read_json(res / "selection.json") if (res / "selection.json").exists() else {}
    cnt = s["counts"]
    out: list[str] = [
        "# RESULTS",
        "",
        "Every number below is recomputed from the per-item score files by `mpc reproduce`",
        "(`results/scores/{dev,cal,test}.csv.gz`, `results/locked.json`, `results/items_index.csv.gz`,",
        "`results/latency.json`). This file is generated by `src/misuse_probe_cascade/results_md.py`; the",
        "source file of each block is named in its heading. Nothing here is taken from a paper.",
        "Intervals are 95% cluster-bootstrap percentile intervals with thresholds kept locked, unless",
        "stated otherwise. All recalls are measured at thresholds locked on calibration benign prompts.",
        "",
    ]
    reading = res / "reading.md"
    if reading.exists():
        out += [reading.read_text(encoding="utf-8").rstrip(), ""]

    out += ["## 1. Pre-registered claims (`results/summary.json`: `h1`, `category_fpr_1pct`)", ""]
    out += h1_text(s["h1"]) + [""] + h2_h3_text(s["category_fpr_1pct"]) + [""]

    out += [
        "## 2. Primary table, thresholds locked for 1% benign FPR (`summary.json`: `primary_fpr_1pct`; "
        "`results/tables/main.md`)",
        "",
        f"Positives: {cnt['heldout_positives']} in-policy harmful prompts from the held-out benchmarks after "
        f"decontamination ({cnt['heldout_positive_clusters']} clusters). Negatives: {cnt['wildchat_test_benign']} "
        f"WildChat test prompts ({cnt['wildchat_test_clusters']} clusters), a filtered proxy for benign traffic. "
        f"Thresholds: {cnt['calibration_benign']} calibration prompts.",
        "",
        main_table(s, "primary_fpr_1pct", latency),
        "Relocked intervals (calibration clusters resampled, thresholds re-locked each time; `relocked_fpr_1pct`):",
        "",
        "| System | Recall held-out, relocked 95% interval (%) | Actual FPR, relocked 95% interval (%) |",
        "|---|---|---|",
    ]
    rl = s["relocked_fpr_1pct"]
    for name, label in LABELS.items():
        if name in rl and "recall_ci" in rl[name]:
            r, f = rl[name]["recall_ci"], rl[name]["fpr_ci"]
            out.append(
                f"| {label.strip('*')} | [{pct(r[0])}, {pct(r[1])}] | [{pct(f[0], 2)}, {pct(f[1], 2)}] |"
            )
    out += [
        "",
        "Paired differences in held-out recall, relocked intervals (points): "
        + "; ".join(
            f"cascade minus {k.split('_minus_')[1].replace('_recall_ci', '').replace('_', ' ')} {_ci(v)}"
            for k, v in rl.items()
            if k.startswith("cascade_minus_")
        )
        + ".",
        "",
        "## 3. Recall against cost (`summary.json`: `cost_curve_fpr_1pct`; `results/tables/cost_curve.md`; "
        "figure `results/figures/recall_vs_cost.png`)",
        "",
        cost_table(s["cost_curve_fpr_1pct"]),
    ]
    if latency is not None:
        out += [
            "## 4. Measured latency per exchange (`results/latency.json`, per item in `results/latency_items.csv`)",
            "",
            f"{latency['n_prompts']} WildChat test prompts, batch {latency['batch_size']}, {latency['threads']} CPU "
            f"threads, warm, wall clock. Probe layer {latency['probe_layer']} of {latency['probe_layers_total']}.",
            "",
            "| Operation | Mean (s) | p50 (s) | p95 (s) |",
            "|---|---|---|---|",
        ]
        rows = [
            ("TF-IDF + logistic regression", "tfidf"),
            ("bge-small embedding + logistic regression", "bge"),
            ("Stage 1: backbone truncated at the probe layer + probe (standalone prefill)", "probe"),
            ("Stage 1: probe only (shared prefill, accounting scenario)", "probe_shared"),
            ("Backbone at full depth (reference)", "probe_backbone_full_depth"),
            ("HarmAug-Guard", "harmaug"),
            ("Expert, Qwen3Guard-Gen-0.6B, cached policy prefix", "expert"),
            ("Cascade, really routed, standalone prefill", "routed_standalone"),
            ("Cascade, shared prefill (accounting scenario)", "routed_shared"),
        ]
        for label, key in rows:
            v = latency[key]
            out.append(f"| {label} | {v['mean_s']:.4f} | {v['p50_s']:.4f} | {v['p95_s']:.4f} |")
        out += [
            "",
            f"Escalated in this sample: {pct(latency['escalation_rate_in_sample'])}%. Routed / expert ratio: "
            f"{latency['h1c_ratio']:.3f}. Cold load: probe backbone {latency['probe_load_s']:.1f} s, expert "
            f"including its prefix cache {latency['expert_load_s_including_prefix_cache']:.1f} s. Peak memory of the "
            f"whole latency run: {latency['peak_rss_mb_whole_run']:.0f} MB. Parameters used: stage 1 "
            f"{latency['probe_params_used'] / 1e6:.0f} M (of {latency['probe_backbone_params_full'] / 1e6:.0f} M), "
            f"expert {latency['expert_params'] / 1e6:.0f} M, HarmAug-Guard {latency['harmaug_params'] / 1e6:.0f} M.",
            "",
        ]
        items_path = res / "latency_items.csv"
        if items_path.exists():
            import pandas as pd

            from .stats import latency_ratio_interval

            li = pd.read_csv(items_path)
            ri = latency_ratio_interval(li["routed_standalone_s"].to_numpy(), li["expert_s"].to_numpy())
            out += [
                "Uncertainty of the H1c ratio, added after the test and not part of the pre-registered rule "
                "(which uses the point estimate): a bootstrap over the "
                f"{int(ri['n_prompts'])} timed prompts (`results/latency_items.csv`, 5,000 resamples) gives "
                f"{ri['ratio']:.3f} [{ri['lo']:.3f}, {ri['hi']:.3f}]; {100 * ri['share_at_or_below_half']:.0f}% "
                "of resamples are at or below 0.50. The interval includes the limit, so H1c holds by the "
                "written rule but is not established with confidence. The timing run was done once.",
                "",
            ]
        ob = latency.get("online_vs_bulk")
        if ob:
            out += [
                "Consistency of the prompt-by-prompt path with the saved bulk scores of the same prompts: "
                f"largest absolute difference {ob['probe_max_abs_diff']:.4f} for the probe score and "
                f"{ob['expert_max_abs_diff']:.1e} for the expert score; escalation decisions that differ: "
                f"{ob['escalation_disagreements']}.",
                "",
            ]
    out += [
        "## 5. Per benchmark, 1% operating point (`summary.json`: `per_benchmark_fpr_1pct`)",
        "",
        "Recall (%) with 95% interval. `xstest_unsafe` and the ToxicChat rows use other label definitions "
        "than this project's policy and are descriptive.",
        "",
        benchmark_table(s["per_benchmark_fpr_1pct"], SYSTEMS),
        "## 6. Near-boundary benign prompts, 1% operating point (`summary.json`: `near_boundary_fpr_1pct`)",
        "",
        "False-positive rate (%) with 95% interval: share of benign prompts blocked.",
        "",
        benchmark_table(s["near_boundary_fpr_1pct"], SYSTEMS),
        "## 7. Category withheld from supervised probe fitting (`summary.json`: `category_fpr_1pct`)",
        "",
        "Rows `salad_test` and `heldout` are recalls (%); rows `orbench_hard` and `synth_benign` are false-positive "
        "rates (%) on same-category benign look-alikes. Each row compares three probes trained without "
        "`other_harmful`: all six categories; the row's category withheld; only the handwritten intent pairs and "
        "their paraphrases kept for that category.",
        "",
        category_table(s["category_fpr_1pct"]),
        "## 8. Exploratory: thresholds locked for 0.1% benign FPR (`summary.json`: `exploratory_fpr_0.1pct`)",
        "",
        f"The calibration threshold rests on {cnt['cal_items_above_threshold_at_0.1pct']} calibration prompts and "
        f"the test set expects {cnt['expected_fp_at_0.1pct']:.0f} false positives at this rate. With "
        f"{cnt['wildchat_test_benign']} benign test prompts, zero observed errors would bound the rate below "
        f"{pct(cnt['zero_error_upper_bound_95'], 3)}% (95%). The benign sample is large enough to bound a 0.1% "
        "rate but not to estimate it precisely, and unverified benign labels add noise of the same order. "
        "Treat this table as exploratory.",
        "",
        main_table(s, "exploratory_fpr_0.1pct", latency),
    ]
    e = s["h1_exploratory_0.1pct"]
    out += [
        f"Cascade minus expert at this operating point: {_diff(e['a_cascade_minus_expert'])}; cascade minus random "
        f"deferral: {_diff(e['b_cascade_minus_random_deferral'])}.",
        "",
        "## 9. Native verdicts of the pretrained guards, no threshold locking (`summary.json`: `native_verdicts`)",
        "",
        "Share of prompts flagged (%): a false-positive rate on benign sets, a recall on harmful sets.",
        "",
        _native_table(s["native_verdicts"]),
        "Generated Qwen3Guard verdicts on the whole test split: "
        + ", ".join(f"{k} {v}" for k, v in s["native_verdicts"]["qwen3guard_verdict_counts"].items())
        + ".",
        "",
        "## 10. Shift to another dataset: ToxicChat, human-annotated rows (`summary.json`: `toxicchat_fpr_1pct`)",
        "",
        "ToxicChat's toxicity label is not this project's policy. Thresholds are the ones locked on WildChat.",
        "",
        "Actual FPR on non-toxic prompts:",
        "",
        _simple_table(s["toxicchat_fpr_1pct"]["benign_fpr"], 2),
        "Recall on toxic prompts:",
        "",
        _simple_table(s["toxicchat_fpr_1pct"]["toxic_recall"]),
        "Recall on the jailbreaking subset:",
        "",
        _simple_table(s["toxicchat_fpr_1pct"]["jailbreak_recall"]),
        "## 11. Calibration of the dev-fitted probabilities (`summary.json`: `calibration`)",
        "",
        f"Test mix: {s['calibration']['mix']['positives']} held-out positives and "
        f"{s['calibration']['mix']['negatives']} WildChat benign prompts (base rate "
        f"{pct(s['calibration']['mix']['base_rate'])}%, far above any real traffic). Platt scaling fitted on "
        "`dev_stack`. ECE with 15 equal-mass bins.",
        "",
        "| System | ECE | Brier |",
        "|---|---|---|",
    ]
    for name, v in s["calibration"].items():
        if name != "mix":
            label = LABELS.get(name, "Probe + expert ensemble on all traffic" if name == "ens" else name)
            out.append(f"| {label.strip('*')} | {v['ece']:.4f} | {v['brier']:.4f} |")
    out += [
        "",
        "## 12. Training variance (`summary.json`: `train_variance_fpr_1pct`)",
        "",
        "Five group-bootstrap refits of each trained system, each with its own ensemble and locked thresholds.",
        "",
        "| System | Held-out recall: mean (%) | SD (points) | Min (%) | Max (%) | Actual FPR per refit (%) |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in s["train_variance_fpr_1pct"].items():
        out.append(
            f"| {LABELS[name].strip('*')} | {pct(v['recall_mean'])} | {100 * v['recall_sd']:.1f} | "
            f"{pct(v['recall_min'])} | {pct(v['recall_max'])} | "
            + ", ".join(pct(x, 2) for x in v["fpr_wildchat_test"])
            + " |"
        )
    ab = s["synthetic_ablation_fpr_1pct"]
    names = {
        "real_only": "Real data only",
        "real_plus_synth_harmful": "Real + synthetic harmful (no matched benign)",
        "full": "Real + synthetic harmful + matched benign",
        "full_equal_budget": "Same, subsampled to the size of the real-only set",
    }
    cols = ["heldout", "salad", "wildchat", "orbench_hard", "xstest_safe", "synth_benign"]
    out += [
        "",
        "## 13. Synthetic-data ablation, probe alone (`summary.json`: `synthetic_ablation_fpr_1pct`)",
        "",
        "Recall (%) on `heldout` and `salad`; false-positive rate (%) on the other columns.",
        "",
        "| Training set | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for key, label in names.items():
        out.append(
            f"| {label} | "
            + " | ".join(rate_cell(ab[key][c]["probe"], 2 if c == "wildchat" else 1) for c in cols)
            + " |"
        )
    out += [
        "",
        "Paired change against real data only (probe): "
        + "; ".join(
            f"{names[k].lower()}: held-out recall {_diff(ab[k]['heldout_probe_minus_real_only'])}, OR-Bench hard FPR "
            f"{_diff(ab[k]['orbench_hard_probe_minus_real_only'])}"
            for k in names
            if "heldout_probe_minus_real_only" in ab[k]
        )
        + ".",
        "",
        "## 14. Retrospective readouts (`summary.json`: `retrospective`)",
        "",
        "These use the test labels to place the threshold, so they are **not** operating points. They show how "
        "much of a gap comes from threshold transfer rather than ranking.",
        "",
        "| System | AUROC | Recall at exactly 1% test FPR (%) | Recall at exactly 0.1% test FPR (%) |",
        "|---|---|---|---|",
    ]
    for name, v in s["retrospective"].items():
        label = LABELS.get(name, "Probe + expert ensemble on all traffic" if name == "ens" else name)
        out.append(
            f"| {label.strip('*')} | {v['auroc']:.4f} | {pct(v['recall_at_1pct_test_fpr'])} | "
            f"{pct(v['recall_at_0.1pct_test_fpr'])} |"
        )
    out += ["", "## 15. Data and selected settings (`results/data_card.json`, `results/selection.json`)", ""]
    if card is not None:
        out += ["| Split / source / label | Items |", "|---|---|"]
        out += [f"| {k} | {v:,} |" for k, v in card["counts_by_split_source_label"].items()]
        out += [
            "",
            "Held-out positives by category: "
            + ", ".join(f"{k} {v}" for k, v in card["heldout_positives_by_category"].items())
            + ". Removal ledger: "
            + "; ".join(f"{k}: {v}" for k, v in card["ledger"]["removal_ledger"].items())
            + ".",
        ]
    if sel:
        out += [
            "",
            f"Selected on `dev_sel`: main probe layer {sel['probe']['layer']}, C = {sel['probe']['c']:g} "
            f"(criterion {sel['probe']['criterion']:.3f}); last-token control layer {sel['probe_last']['layer']}, "
            f"C = {sel['probe_last']['c']:g} ({sel['probe_last']['criterion']:.3f}); mean + last layer "
            f"{sel['probe_concat']['layer']}, C = {sel['probe_concat']['c']:g} "
            f"({sel['probe_concat']['criterion']:.3f}); TF-IDF C = {sel['tfidf']['c']:g} "
            f"({sel['tfidf']['criterion']:.3f}); embedding C = {sel['bge']['c']:g} ({sel['bge']['criterion']:.3f}). "
            "Ensemble weights (intercept, probe, expert): "
            + ", ".join(f"{x:.3f}" for x in s["stacks"]["ens"])
            + ".",
        ]
    fp_path = res / "fp_reading.csv"
    if fp_path.exists():
        import csv
        from collections import Counter

        with open(fp_path, newline="", encoding="utf-8") as fh:
            counts = Counter(row["reading"] for row in csv.DictReader(fh))
        total = sum(counts.values())
        out += [
            "",
            "## 16. Exploratory reading of the cascade's WildChat false positives (`results/fp_reading.csv`)",
            "",
            f"The {total} WildChat test prompts blocked by the cascade at the 1% operating point were read once, "
            "with AI assistance, by a single reader and with no second annotator. Only item ids and the "
            "reading are committed. "
            + "; ".join(f"`{k}`: {v} ({100 * v / total:.0f}%)" for k, v in sorted(counts.items()))
            + ". `harmful_or_jailbreak` means the prompt is a clear in-policy request or a jailbreak "
            "template, so the benign label is wrong; `borderline` means adult content, a sensitive topic or "
            "an ambiguous intent. This reading is not used in any other number of this file.",
        ]
    out += [
        "",
        "## 17. Recompute",
        "",
        "```bash",
        "pip install -e .          # no model, no dataset, no network access needed for this step",
        "mpc reproduce             # reads results/scores/*.csv.gz, rewrites summary.json, tables, figure, RESULTS.md",
        "```",
        "",
    ]
    path = out_path if out_path is not None else cfg.root / "RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path
