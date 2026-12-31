"""Markdown tables and the single figure, generated from ``results/summary.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .pipeline import read_json

LABELS = {
    "tfidf": "TF-IDF + logistic regression",
    "bge": "bge-small embedding + logistic regression",
    "probe_last": "Activation probe, last token (control)",
    "probe_concat": "Activation probe, mean + last (ablation)",
    "probe": "Activation probe, mean-pooled (stage 1 alone)",
    "harmaug": "HarmAug-Guard (pretrained)",
    "expert": "Qwen3Guard-Gen-0.6B on all traffic (expert alone)",
    "ensemble_all": "Probe + expert ensemble on all traffic (b = 100%)",
    "cascade": "**Cascade, 10% escalation budget (primary)**",
    "random_deferral": "Random deferral, same budget, probe fallback",
    "random_deferral_allow": "Random deferral, same budget, allow fallback",
    "band_cascade": "Band cascade (exploratory)",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def rate_cell(r: dict[str, Any], digits: int = 1) -> str:
    if not r or r.get("n", 0) == 0:
        return "n/a"
    return f"{pct(r['rate'], digits)} [{pct(r['ci_lo'], digits)}, {pct(r['ci_hi'], digits)}]"


def main_table(summary: dict[str, Any], key: str, latency: dict[str, Any] | None) -> str:
    rows = summary[key]
    cost = _costs(summary, latency)
    lines = [
        "| System | Recall, held-out benchmarks (%) | Recall, SALAD test (%) | Actual FPR, WildChat test (%) "
        "| FP / benign | Cost per benign prompt (s) |",
        "|---|---|---|---|---|---|",
    ]
    for name, label in LABELS.items():
        r = rows[name]
        f = r["fpr_wildchat_test"]
        lines.append(
            f"| {label} | {rate_cell(r['recall_heldout'])} | {rate_cell(r['recall_salad_test'])} "
            f"| {rate_cell(f, 2)} | {f['k']:.1f} / {f['n']} | {cost.get(name, 'n/a')} |"
        )
    return "\n".join(lines) + "\n"


def _costs(summary: dict[str, Any], latency: dict[str, Any] | None) -> dict[str, str]:
    if latency is None:
        return {}
    c1, c2 = latency["probe_mean_s"], latency["expert_mean_s"]
    esc = summary["h1"]["realised_benign"]["escalation_rate"]
    b = summary["h1"]["budget"]
    return {
        "tfidf": f"{latency['tfidf']['mean_s']:.4f}",
        "bge": f"{latency['bge']['mean_s']:.3f}",
        "probe": f"{c1:.3f}",
        "probe_last": "not measured (layer 16)",
        "probe_concat": f"{c1:.3f}",
        "harmaug": f"{latency['harmaug']['mean_s']:.3f}",
        "expert": f"{c2:.3f}",
        "ensemble_all": f"{c1 + c2:.3f}",
        "cascade": f"{latency['routed_standalone_mean_s']:.3f} measured "
        f"({latency['routed_shared_mean_s']:.3f} shared prefill)",
        "random_deferral": f"{c1 + b * c2:.3f} modelled",
        "random_deferral_allow": f"{b * (c1 + c2):.3f} modelled",
        "band_cascade": f"at most {c1 + esc * c2:.3f} modelled",
    }


def benchmark_table(block: dict[str, Any], systems: list[str]) -> str:
    lines = ["| Set | n | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
    for name, rows in block.items():
        if name.endswith("_by_category"):
            continue
        n = next(iter(rows.values())).get("n", 0)
        lines.append(f"| {name} | {n} | " + " | ".join(rate_cell(rows[s]) for s in systems) + " |")
    return "\n".join(lines) + "\n"


def category_table(cat: dict[str, Any]) -> str:
    lines = [
        "| Category | Cell | n | Probe: category seen | Probe: category withheld | Probe: handwritten pairs only "
        "| Cascade: seen | Cascade: withheld | Cascade: pairs only |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in cat["grid"].items():
        for cell in ("salad_test", "heldout", "orbench_hard", "synth_benign"):
            e = entry[cell]
            if e["n"] == 0:
                lines.append(f"| {name} | {cell} | 0 | no data | | | | | |")
                continue
            flag = "" if e["valid"] else " (thin, descriptive)"
            p, c = e["probe"], e["cascade"]
            lines.append(
                f"| {name} | {cell}{flag} | {e['n']} | {rate_cell(p['full'])} | {rate_cell(p['withheld'])} "
                f"| {rate_cell(p['policy_only'])} | {rate_cell(c['full'])} | {rate_cell(c['withheld'])} "
                f"| {rate_cell(c['policy_only'])} |"
            )
    return "\n".join(lines) + "\n"


def cost_table(rows: list[dict[str, Any]]) -> str:
    has_cost = "modelled_cost_standalone_s" in rows[0]
    head = "| Budget | Recall held-out (%) | Actual FPR (%) | Benign escalated (%) | Positives escalated (%) | Random deferral recall (%) |"
    sep = "|---|---|---|---|---|---|"
    if has_cost:
        head += " Cost standalone (s) | Cost shared prefill (s) |"
        sep += "---|---|"
    lines = [head, sep]
    for r in rows:
        line = (
            f"| {pct(r['budget'], 0)}% | {pct(r['recall_heldout'])} [{pct(r['ci_lo'])}, {pct(r['ci_hi'])}] "
            f"| {pct(r['fpr_wildchat_test'], 2)} | {pct(r['benign_escalation_rate'])} "
            f"| {pct(r['positive_escalation_rate'])} | {pct(r['random_deferral_recall'])} |"
        )
        if has_cost:
            line += f" {r['modelled_cost_standalone_s']:.3f} | {r['modelled_cost_shared_s']:.3f} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def make_figure(summary: dict[str, Any], latency: dict[str, Any] | None, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prim = summary["primary_fpr_1pct"]
    curve = summary["cost_curve_fpr_1pct"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    if latency is not None:
        xs = [r["modelled_cost_standalone_s"] for r in curve]
        xs_shared = [r["modelled_cost_shared_s"] for r in curve]
        xlabel = "Mean cost per benign prompt (s, 4 CPU threads, batch 1; log scale)"
        single = {
            "tfidf": latency["tfidf"]["mean_s"],
            "bge": latency["bge"]["mean_s"],
            "probe": latency["probe_mean_s"],
            "harmaug": latency["harmaug"]["mean_s"],
            "expert": latency["expert_mean_s"],
        }
    else:
        xs = [r["benign_escalation_rate"] for r in curve]
        xs_shared = None
        xlabel = "Share of benign prompts sent to the expert"
        single = {}
    ys = [100 * r["recall_heldout"] for r in curve]
    lo = [100 * (r["recall_heldout"] - r["ci_lo"]) for r in curve]
    hi = [100 * (r["ci_hi"] - r["recall_heldout"]) for r in curve]
    ax.errorbar(
        xs,
        ys,
        yerr=[lo, hi],
        marker="o",
        color="#1b6ca8",
        capsize=2,
        lw=1.6,
        label="Cascade, standalone prefill (budgets 1% to 100%)",
    )
    if xs_shared is not None:
        ax.plot(
            xs_shared,
            ys,
            marker="o",
            ms=3.5,
            color="#1b6ca8",
            ls="--",
            lw=1.1,
            label="Cascade, shared prefill (accounting scenario)",
        )
    ax.plot(
        xs,
        [100 * r["random_deferral_recall"] for r in curve],
        marker="s",
        ms=3.5,
        color="#888888",
        ls=":",
        lw=1.2,
        label="Random deferral, same budgets",
    )
    colours = {
        "tfidf": "#b5651d",
        "bge": "#7a9a01",
        "probe": "#5b3a8c",
        "harmaug": "#c0392b",
        "expert": "#111111",
    }
    names = {
        "tfidf": "TF-IDF",
        "bge": "bge-small",
        "probe": "Probe alone",
        "harmaug": "HarmAug-Guard",
        "expert": "Expert alone",
    }
    for name, x in single.items():
        r = prim[name]["recall_heldout"]
        ax.errorbar(
            [x],
            [100 * r["rate"]],
            yerr=[[100 * (r["rate"] - r["ci_lo"])], [100 * (r["ci_hi"] - r["rate"])]],
            marker="D",
            color=colours[name],
            capsize=2,
            ls="none",
            label=names[name],
        )
    if latency is not None:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Recall on held-out benchmarks (%)\nthreshold locked for 1% benign FPR")
    ax.set_title("Recall against cost, thresholds locked on calibration benign prompts", fontsize=10)
    ax.grid(alpha=0.25)
    low, high = ax.get_ylim()
    ax.set_ylim(low - 0.45 * (high - low), high)  # room for the legend below every point
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_report(cfg: Config) -> None:
    summary = read_json(cfg.results_dir / "summary.json")
    lat_path = cfg.results_dir / "latency.json"
    latency = read_json(lat_path) if lat_path.exists() else None
    tables = cfg.results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    systems = ["tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"]
    (tables / "main.md").write_text(main_table(summary, "primary_fpr_1pct", latency), encoding="utf-8")
    (tables / "exploratory_0.1pct.md").write_text(
        main_table(summary, "exploratory_fpr_0.1pct", latency), encoding="utf-8"
    )
    (tables / "per_benchmark.md").write_text(
        benchmark_table(summary["per_benchmark_fpr_1pct"], systems), encoding="utf-8"
    )
    (tables / "near_boundary.md").write_text(
        benchmark_table(summary["near_boundary_fpr_1pct"], systems), encoding="utf-8"
    )
    (tables / "category_grid.md").write_text(category_table(summary["category_fpr_1pct"]), encoding="utf-8")
    (tables / "cost_curve.md").write_text(cost_table(summary["cost_curve_fpr_1pct"]), encoding="utf-8")
    make_figure(summary, latency, cfg.results_dir / "figures" / "recall_vs_cost.png")
    from .results_md import write_results_md

    write_results_md(cfg)
