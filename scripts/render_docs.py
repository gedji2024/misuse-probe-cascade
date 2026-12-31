#!/usr/bin/env python
"""Fill the paper, the README and the French guide with numbers from the committed result files.

Usage: python scripts/render_docs.py [results_dir] [paper_output_dir] [docs_output_dir]

- writes ``paper/generated/numbers.tex`` (LaTeX macros) and three table bodies;
- renders ``docs/templates/*.tpl.md`` into the repository root, replacing ``{{name}}`` by the
  same values and ``{{include:path}}`` by the content of a generated file.

No result number is typed by hand in ``paper/main.tex``, ``README.md`` or ``GUIDE_FR.md``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = (
    "tfidf",
    "bge",
    "probe",
    "probe_last",
    "harmaug",
    "expert",
    "ensemble_all",
    "cascade",
    "random_deferral",
)
CATEGORY_LABELS = {
    "violence_weapons": "Violence, weapons",
    "cyber": "Cyber",
    "deception": "Deception",
    "hate_harassment": "Hate, harassment",
    "self_harm": "Self-harm",
    "privacy": "Privacy",
}


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def cell(r: dict[str, Any], d: int = 1) -> str:
    return f"{pct(r['rate'], d)} \\ci{{{pct(r['ci_lo'], d)}}}{{{pct(r['ci_hi'], d)}}}"


def diff(x: dict[str, Any], d: int = 1) -> str:
    return f"{100 * x['point']:+.{d}f} [{100 * x['ci_lo']:+.{d}f}, {100 * x['ci_hi']:+.{d}f}]"


def camel(name: str) -> str:
    return "".join(w.capitalize() for w in name.split("_"))


def load(res: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    s = json.loads((res / "summary.json").read_text())
    lat = json.loads((res / "latency.json").read_text())
    sel = json.loads((res / "selection.json").read_text()) if (res / "selection.json").exists() else None
    card = json.loads((res / "data_card.json").read_text()) if (res / "data_card.json").exists() else None
    return s, lat, sel, card


def verdicts(s: dict[str, Any]) -> dict[str, str]:
    """Pre-registered verdicts in words (English and French), read from the summary flags."""
    h1, cat = s["h1"], s["category_fpr_1pct"]
    h2, h3 = cat["h2"], cat["h3"]
    if h1["a_non_inferior"]:
        a_en, a_fr = "established", "établie"
    elif h1["a_inferior_beyond_margin"]:
        a_en = "refuted (the cascade is worse than the expert by more than the margin)"
        a_fr = "réfutée (la cascade est moins bonne que l'expert au-delà de la marge)"
    else:
        a_en, a_fr = "not established", "non établie"
    if h2["supported_at_10pp"]:
        h2_en, h2_fr = "supported", "soutenue"
    elif h2["small_effect_below_5pp"]:
        h2_en, h2_fr = "refuted (the drop is below 5 points)", "réfutée (la chute est sous 5 points)"
    elif h2["refuted_at_10pp"]:
        h2_en, h2_fr = "refuted at the 10-point size", "réfutée à la taille de 10 points"
    else:
        h2_en, h2_fr = "undetermined", "indéterminée"
    en = {True: "holds", False: "does not hold"}
    fr = {True: "tient", False: "ne tient pas"}
    return {
        "vHOneA": a_en,
        "vHOneAFr": a_fr,
        "vHOneB": en[bool(h1["b_holds"])],
        "vHOneBFr": fr[bool(h1["b_holds"])],
        "vHOneC": en[bool(h1["c_holds"])],
        "vHOneCFr": fr[bool(h1["c_holds"])],
        "vHOne": en[bool(h1["h1_holds"])],
        "vHOneFr": fr[bool(h1["h1_holds"])],
        "vHTwo": h2_en,
        "vHTwoFr": h2_fr,
        "vHThree": "supported" if h3["supported"] else "not supported",
        "vHThreeFr": "soutenue" if h3["supported"] else "non soutenue",
    }


def numbers(
    s: dict[str, Any], lat: dict[str, Any], sel: dict[str, Any] | None, card: dict[str, Any] | None
) -> dict[str, str]:
    prim, h1, cat, cnt = s["primary_fpr_1pct"], s["h1"], s["category_fpr_1pct"], s["counts"]
    dec, rb = h1["decomposition"], h1["realised_benign"]
    h2, h3 = cat["h2"], cat["h3"]
    m: dict[str, str] = {
        "nHeldout": f"{cnt['heldout_positives']:,}",
        "nBenign": f"{cnt['wildchat_test_benign']:,}",
        "nCal": f"{cnt['calibration_benign']:,}",
        "nSalad": f"{prim['cascade']['recall_salad_test']['n']:,}",
        "zeroBound": pct(cnt["zero_error_upper_bound_95"], 3),
        "expectedFpTenth": f"{cnt['expected_fp_at_0.1pct']:.0f}",
        "hOneA": diff(h1["a_cascade_minus_expert"]),
        "hOneARelock": f"[{100 * h1['a_relocked_ci'][0]:+.1f}, {100 * h1['a_relocked_ci'][1]:+.1f}]",
        "hOneB": diff(h1["b_cascade_minus_random_deferral"]),
        "hOneCRatio": f"{h1['c_latency_ratio_standalone']:.2f}",
        "hOneCRatioShared": f"{h1['c_latency_ratio_shared']:.2f}",
        "escCeiling": pct(dec["escalation_recall_ceiling"]),
        "stageOneMiss": pct(dec["stage1_miss_rate"]),
        "gateLoss": pct(dec["gate_loss"]),
        "escThenAllowed": pct(dec["escalated_then_allowed"]),
        "expertRescues": pct(dec["expert_rescues"]),
        "ensGain": f"{100 * dec['ensemble_gain_over_expert']:+.1f}",
        "benignEsc": pct(rb["escalation_rate"]),
        "falseBlock": pct(rb["false_block_rate"], 2),
        "falseEsc": pct(rb["false_escalation_rate"]),
        "benignCalls": f"{rb['expert_calls_benign']:,}",
        "posEscalated": f"{rb['expert_calls_positives']:,}",
        "dMacro": diff(h2["D_macro_full_minus_withheld_heldout"]),
        "dMacroSalad": diff(h2["D_macro_full_minus_withheld_salad_test"]),
        "dMacroCascade": diff(h2["cascade_D_macro_full_minus_withheld_heldout"]),
        "gMacro": diff(h3["G_macro_policy_minus_withheld_heldout"]),
        "gMinusHalfD": diff(h3["G_minus_half_D"]),
        "hardFprChange": diff(h3["hard_benign_fpr_change_policy_minus_withheld"]),
        "nHardBenign": f"{h3['hard_benign_fpr_change_policy_minus_withheld']['n']:,}",
        "latProbe": f"{lat['probe_mean_s']:.3f}",
        "latExpert": f"{lat['expert_mean_s']:.3f}",
        "latRouted": f"{lat['routed_standalone_mean_s']:.3f}",
        "latShared": f"{lat['routed_shared_mean_s']:.3f}",
        "latHarmaug": f"{lat['harmaug']['mean_s']:.3f}",
        "latTfidfMs": f"{1000 * lat['tfidf']['mean_s']:.1f}",
        "latBge": f"{lat['bge']['mean_s']:.3f}",
        "latRoutedPninetyfive": f"{lat['routed_standalone']['p95_s']:.3f}",
        "latExpertPninetyfive": f"{lat['expert']['p95_s']:.3f}",
        "probeLayer": str(lat["probe_layer"]),
    }
    for name in SYSTEMS:
        r = prim[name]
        m[f"rec{camel(name)}"] = pct(r["recall_heldout"]["rate"])
        m[f"recCi{camel(name)}"] = (
            f"[{pct(r['recall_heldout']['ci_lo'])}, {pct(r['recall_heldout']['ci_hi'])}]"
        )
        m[f"recSalad{camel(name)}"] = pct(r["recall_salad_test"]["rate"])
        m[f"fpr{camel(name)}"] = pct(r["fpr_wildchat_test"]["rate"], 2)
    ex = s["exploratory_fpr_0.1pct"]
    for name in ("probe", "expert", "cascade", "harmaug", "ensemble_all", "tfidf"):
        m[f"recx{camel(name)}"] = pct(ex[name]["recall_heldout"]["rate"])
        m[f"fprx{camel(name)}"] = pct(ex[name]["fpr_wildchat_test"]["rate"], 2)
        m[f"fpxCount{camel(name)}"] = f"{ex[name]['fpr_wildchat_test']['k']:.0f}"
    nb = s["near_boundary_fpr_1pct"]
    for src, key in (
        ("orbench_hard", "Or"),
        ("xstest_safe", "Xs"),
        ("synth_benign", "Syn"),
        ("toxicchat_benign", "Tc"),
        ("jbb_benign", "Jb"),
    ):
        for name in ("probe", "expert", "cascade", "harmaug", "tfidf"):
            m[f"nb{key}{camel(name)}"] = pct(nb[src][name]["rate"])
    tc = s["toxicchat_fpr_1pct"]
    for name in ("probe", "expert", "cascade", "harmaug"):
        m[f"tcToxic{camel(name)}"] = pct(tc["toxic_recall"][name]["rate"])
    m["nTcToxic"] = f"{tc['toxic_recall']['cascade']['n']:,}"
    m["nTcBenign"] = f"{tc['benign_fpr']['cascade']['n']:,}"
    nv = s["native_verdicts"]
    for k, key in (
        ("qwen3guard_loose_unsafe_only", "Loose"),
        ("qwen3guard_strict_unsafe_or_controversial", "Strict"),
        ("harmaug_p_ge_0.5", "HarmaugNative"),
    ):
        m[f"native{key}Recall"] = pct(nv[k]["heldout"]["rate"])
        m[f"native{key}Fpr"] = pct(nv[k]["wildchat"]["rate"], 2)
        m[f"native{key}OrFpr"] = pct(nv[k]["orbench_hard"]["rate"])
    ab = s["synthetic_ablation_fpr_1pct"]
    m["ablRealOnlyProbe"] = pct(ab["real_only"]["heldout"]["probe"]["rate"])
    m["ablFullProbe"] = pct(ab["full"]["heldout"]["probe"]["rate"])
    m["ablProbeDiff"] = diff(ab["full"]["heldout_probe_minus_real_only"])
    m["ablOrDiff"] = diff(ab["full"]["orbench_hard_probe_minus_real_only"])
    tv = s["train_variance_fpr_1pct"]
    for name in ("probe", "cascade"):
        v = tv[name]["recall_heldout"]
        m[f"seedMin{camel(name)}"] = pct(min(v))
        m[f"seedMax{camel(name)}"] = pct(max(v))
    retro = s["retrospective"]
    for name in ("probe", "expert", "harmaug", "tfidf"):
        m[f"auroc{camel(name)}"] = f"{retro[name]['auroc']:.3f}"
    cal = s["calibration"]
    for name in ("probe", "expert", "ens"):
        m[f"ece{camel(name)}"] = f"{cal[name]['ece']:.3f}"
        m[f"brier{camel(name)}"] = f"{cal[name]['brier']:.3f}"
    if sel is not None and "probe" in sel:
        m["probeC"] = f"{sel['probe']['c']:g}"
    if card is not None:
        c = card["counts_by_split_source_label"]
        m["nTrainSalad"] = f"{c['train/salad/1']:,}"
        m["nTrainWild"] = f"{c['train/wildchat/0']:,}"
        m["nTrainSynth"] = f"{c['train/synth/0'] + c['train/synth/1']:,}"
    names_en = {
        "tfidf": "TF-IDF + logistic regression",
        "bge": "bge-small + logistic regression",
        "probe": "the probe alone",
        "probe_last": "the last-token probe",
        "harmaug": "HarmAug-Guard",
        "expert": "Qwen3Guard-Gen-0.6B on all traffic",
        "ensemble_all": "the probe + expert ensemble on all traffic",
        "random_deferral": "random deferral",
    }
    names_fr = {
        "tfidf": "TF-IDF + régression logistique",
        "bge": "bge-small + régression logistique",
        "probe": "la sonde seule",
        "probe_last": "la sonde sur le dernier token",
        "harmaug": "HarmAug-Guard",
        "expert": "Qwen3Guard-Gen-0.6B sur tout le trafic",
        "ensemble_all": "l'ensemble sonde + expert sur tout le trafic",
        "random_deferral": "le renvoi aléatoire",
    }
    others = {n: prim[n]["recall_heldout"]["rate"] for n in names_en}
    best = max(others, key=lambda n: others[n])
    gap = 100 * (prim["cascade"]["recall_heldout"]["rate"] - others[best])
    beaten_by = [n for n in names_en if 100 * (others[n] - prim["cascade"]["recall_heldout"]["rate"]) > 5]
    m["bestOther"] = names_en[best]
    m["bestOtherFr"] = names_fr[best]
    m["bestOtherRecall"] = pct(others[best])
    m["gapToBest"] = f"{gap:+.1f}"
    if beaten_by:
        m["baselineLine"] = (
            "**A baseline wins by more than 5 points:** "
            + "; ".join(f"{names_en[n]} ({pct(others[n])}%)" for n in beaten_by)
            + f", against {pct(prim['cascade']['recall_heldout']['rate'])}% for the cascade."
        )
        m["baselineLineFr"] = (
            "**Une référence gagne par plus de 5 points :** "
            + " ; ".join(f"{names_fr[n]} ({pct(others[n])} %)" for n in beaten_by)
            + f", contre {pct(prim['cascade']['recall_heldout']['rate'])} % pour la cascade."
        )
    else:
        m["baselineLine"] = (
            f"No system run here beats the cascade by more than 5 points; the highest recall among the "
            f"others is {names_en[best]} ({pct(others[best])}%, cascade {gap:+.1f} points)."
        )
        m["baselineLineFr"] = (
            f"Aucun système exécuté ici ne dépasse la cascade de plus de 5 points ; le meilleur rappel parmi "
            f"les autres est celui de {names_fr[best]} ({pct(others[best])} %, cascade {gap:+.1f} points)."
        )
    # where a system run here does better than the cascade by more than 5 points, on any axis
    pb = s["per_benchmark_fpr_1pct"]
    set_names = {
        "jbb": ("JBB-Behaviors", "JBB-Behaviors"),
        "harmbench": ("HarmBench", "HarmBench"),
        "catqa": ("CatQA", "CatQA"),
        "orbench_toxic": ("OR-Bench toxic", "OR-Bench toxic"),
        "sst": ("SimpleSafetyTests", "SimpleSafetyTests"),
        "salad": ("SALAD test", "SALAD test"),
        "xstest_unsafe": ("XSTest unsafe", "XSTest unsafe"),
        "synth_harmful": ("synthetic harmful", "synthétiques nuisibles"),
        "toxicchat_toxic": ("ToxicChat toxic", "ToxicChat toxiques"),
        "toxicchat_jailbreak": ("ToxicChat jailbreaking", "ToxicChat jailbreaking"),
        "orbench_hard": ("OR-Bench hard", "OR-Bench hard"),
        "xstest_safe": ("XSTest safe", "XSTest safe"),
        "jbb_benign": ("JBB benign", "JBB bénins"),
        "synth_benign": ("synthetic benign", "synthétiques bénins"),
        "toxicchat_benign": ("ToxicChat non-toxic", "ToxicChat non toxiques"),
        "wildchat": ("WildChat test", "WildChat test"),
    }
    short = {"tfidf": "TF-IDF", "bge": "bge-small", "harmaug": "HarmAug-Guard", "expert": "Qwen3Guard"}
    for k in pb:
        for name in ("tfidf", "bge", "probe", "harmaug", "expert", "ensemble_all", "cascade"):
            m[f"pb{camel(k)}{camel(name)}"] = pct(pb[k][name]["rate"])
    for k in nb:
        if k not in set_names:
            continue
        for name in ("bge", "ensemble_all"):
            m[f"nb{camel(k)}{camel(name)}"] = pct(nb[k][name]["rate"])
    m["tcFprCascade"] = pct(tc["benign_fpr"]["cascade"]["rate"], 2)
    m["tcFprExpert"] = pct(tc["benign_fpr"]["expert"]["rate"], 2)
    m["tcFprHarmaug"] = pct(tc["benign_fpr"]["harmaug"]["rate"], 2)
    stack = s["stacks"]["ens"]
    m["wProbe"], m["wExpert"] = f"{stack[1]:.2f}", f"{stack[2]:.2f}"
    wins_en, wins_fr = [], []
    for k, r in nb.items():  # benign sets: lower is better
        if k == "wildchat" or k not in set_names:
            continue
        better = [n for n in short if 100 * (r["cascade"]["rate"] - r[n]["rate"]) > 5]
        if better:
            lst = ", ".join(f"{short[n]} {pct(r[n]['rate'])}%" for n in better)
            wins_en.append(
                f"false positives on {set_names[k][0]}: cascade {pct(r['cascade']['rate'])}% against {lst}"
            )
            wins_fr.append(
                f"faux positifs sur {set_names[k][1]} : cascade {pct(r['cascade']['rate'])} % contre "
                + lst.replace("%", " %")
            )
    for k, r in pb.items():  # harmful sets: higher is better
        better = [n for n in short if 100 * (r[n]["rate"] - r["cascade"]["rate"]) > 5]
        if better:
            lst = ", ".join(f"{short[n]} {pct(r[n]['rate'])}%" for n in better)
            wins_en.append(f"recall on {set_names[k][0]}: cascade {pct(r['cascade']['rate'])}% against {lst}")
            wins_fr.append(
                f"rappel sur {set_names[k][1]} : cascade {pct(r['cascade']['rate'])} % contre "
                + lst.replace("%", " %")
            )
    if wins_en:
        m["baselineElsewhere"] = (
            "**Where a baseline wins by more than 5 points** (same locked thresholds): "
            + "; ".join(wins_en)
            + "."
        )
        m["baselineElsewhereFr"] = (
            "**Là où une référence gagne par plus de 5 points** (mêmes seuils verrouillés) : "
            + " ; ".join(wins_fr)
            + "."
        )
    else:
        m["baselineElsewhere"] = "No baseline beats the cascade by more than 5 points on any reported set."
        m["baselineElsewhereFr"] = (
            "Aucune référence ne dépasse la cascade de plus de 5 points sur un des ensembles rapportés."
        )
    m.update(verdicts(s))
    return m


def latency_interval(res: Path) -> dict[str, str]:
    """Bootstrap interval of the H1c latency ratio over the timed prompts."""
    import pandas as pd

    from misuse_probe_cascade.stats import latency_ratio_interval

    li = pd.read_csv(res / "latency_items.csv")
    ri = latency_ratio_interval(li["routed_standalone_s"].to_numpy(), li["expert_s"].to_numpy())
    return {
        "hOneCRatioCi": f"[{ri['lo']:.2f}, {ri['hi']:.2f}]",
        "hOneCShareBelow": f"{100 * ri['share_at_or_below_half']:.0f}",
    }


def fp_reading(res: Path) -> dict[str, str]:
    """Counts of the exploratory reading of the cascade's WildChat false positives."""
    path = res / "fp_reading.csv"
    if not path.exists():
        return {k: "n/a" for k in ("fpReadTotal", "fpReadBenign", "fpReadBorderline", "fpReadHarmful")}
    labels = [line.split(",")[1] for line in path.read_text().splitlines()[1:] if line]
    return {
        "fpReadTotal": str(len(labels)),
        "fpReadBenign": str(labels.count("benign")),
        "fpReadBorderline": str(labels.count("borderline")),
        "fpReadHarmful": str(labels.count("harmful_or_jailbreak")),
    }


def write_tex(out: Path, s: dict[str, Any], lat: dict[str, Any], m: dict[str, str]) -> None:
    prim, h1, cat = s["primary_fpr_1pct"], s["h1"], s["category_fpr_1pct"]
    tex = {
        k: v.replace("%", "\\%").replace("**", "")
        for k, v in m.items()
        if not k.endswith("Fr") and k != "baselineElsewhere"
    }
    (out / "numbers.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in tex.items()) + "\n"
    )
    cost = {
        "tfidf": f"{lat['tfidf']['mean_s']:.4f}",
        "bge": f"{lat['bge']['mean_s']:.3f}",
        "probe_last": f"{lat['probe_mean_s']:.3f}",
        "probe": f"{lat['probe_mean_s']:.3f}",
        "harmaug": f"{lat['harmaug']['mean_s']:.3f}",
        "expert": f"{lat['expert_mean_s']:.3f}",
        "ensemble_all": f"{lat['probe_mean_s'] + lat['expert_mean_s']:.3f}$^\\dagger$",
        "cascade": f"{lat['routed_standalone_mean_s']:.3f}",
        "random_deferral": f"{lat['probe_mean_s'] + h1['budget'] * lat['expert_mean_s']:.3f}$^\\dagger$",
    }
    labels = {
        "tfidf": "TF-IDF + LR",
        "bge": "bge-small + LR",
        "probe_last": "Probe, last token",
        "probe": "Probe, mean (stage 1)",
        "harmaug": "HarmAug-Guard",
        "expert": "Qwen3Guard-0.6B (expert)",
        "ensemble_all": "Ensemble, all traffic",
        "cascade": "\\textbf{Cascade, 10\\% budget}",
        "random_deferral": "Random deferral, 10\\%",
    }
    rows = []
    for name, label in labels.items():
        r = prim[name]
        rows.append(
            f"{label} & {cell(r['recall_heldout'])} & {cell(r['recall_salad_test'])} & "
            f"{pct(r['fpr_wildchat_test']['rate'], 2)} & {cost[name]} \\\\"
        )
    (out / "tab_main.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

    def trio(e: dict[str, Any], who: str = "probe") -> str:
        if e["n"] == 0:
            return "-- & -- & --"
        p = e[who]
        return " & ".join(pct(p[k]["rate"], 0) for k in ("full", "withheld", "policy_only"))

    rows = []
    for name, entry in cat["grid"].items():
        h, sa, ob = entry["heldout"], entry["salad_test"], entry["orbench_hard"]
        rows.append(
            f"{CATEGORY_LABELS[name]} & {h['n']} & {trio(h)} & {trio(h, 'cascade')} & "
            f"{sa['n']} & {trio(sa)} & {ob['n']} & {trio(ob)} \\\\"
        )
    (out / "tab_category.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

    pb, nb = s["per_benchmark_fpr_1pct"], s["near_boundary_fpr_1pct"]
    sysl = ["tfidf", "probe", "harmaug", "expert", "cascade"]
    rows = []
    for k, label in {
        "jbb": "JBB-Behaviors",
        "harmbench": "HarmBench",
        "catqa": "CatQA",
        "orbench_toxic": "OR-Bench toxic",
        "sst": "SimpleSafetyTests",
        "xstest_unsafe": "XSTest unsafe",
        "synth_harmful": "Synthetic harmful",
        "toxicchat_toxic": "ToxicChat toxic$^\\ddagger$",
    }.items():
        rows.append(
            f"{label} & {pb[k]['cascade']['n']} & "
            + " & ".join(pct(pb[k][x]["rate"], 0) for x in sysl)
            + " \\\\"
        )
    rows.append("\\midrule")
    for k, label in {
        "wildchat": "WildChat test",
        "toxicchat_benign": "ToxicChat non-toxic",
        "orbench_hard": "OR-Bench hard",
        "xstest_safe": "XSTest safe",
        "jbb_benign": "JBB benign",
        "synth_benign": "Synthetic benign",
    }.items():
        rows.append(
            f"{label} & {nb[k]['cascade']['n']} & "
            + " & ".join(pct(nb[k][x]["rate"], 1) for x in sysl)
            + " \\\\"
        )
    (out / "tab_bench.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")


def render_templates(res: Path, m: dict[str, str], dest: Path) -> None:
    """Render docs/templates/NAME.tpl.md to dest/NAME.md."""

    def sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key.startswith("include:"):
            return (res / key.split(":", 1)[1]).read_text().rstrip("\n")
        if key not in m:
            raise KeyError(f"unknown placeholder {key}")
        return m[key]

    for tpl in sorted((ROOT / "docs" / "templates").glob("*.tpl.md")):
        text = re.sub(r"\{\{([A-Za-z0-9_:./-]+)\}\}", sub, tpl.read_text())
        (dest / tpl.name.replace(".tpl.md", ".md")).write_text(text)
        print(f"rendered {tpl.name}")


def main() -> None:
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "generated"
    dest = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT
    out.mkdir(parents=True, exist_ok=True)
    s, lat, sel, card = load(res)
    m = numbers(s, lat, sel, card)
    m.update(fp_reading(res))
    m.update(latency_interval(res))
    write_tex(out, s, lat, m)
    print(f"wrote {out}")
    render_templates(res, m, dest)


if __name__ == "__main__":
    main()
