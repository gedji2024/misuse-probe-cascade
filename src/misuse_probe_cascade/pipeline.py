"""Pipeline steps: feature extraction, guard scoring, model selection, fitting, locking.

Order of use (see ``cli.py``): extract sel -> embed pre -> guards dev,cal -> select ->
extract traincal -> fit (writes ``results/locked.json``) -> [commit] -> extract test ->
embed test -> guards test -> score-test -> evaluate.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import cascade as csc
from .config import Config
from .data import load_items
from .metrics import platt_fit
from .models import (
    FeatureStore,
    LinearProbe,
    apply_stack,
    fit_embedding_lr,
    fit_linear_probe,
    fit_stack,
    fit_tfidf,
    selection_criterion,
)

PROBE_KINDS = ("mean", "last", "concat")
PROBE_NAMES = {"mean": "probe", "last": "probe_last", "concat": "probe_concat"}
ABLATIONS = ("real_only", "real_synthharm", "full_equal")
DEV_SPLITS = ("dev_sel", "dev_stack")


# --------------------------------------------------------------------------- paths


def features_path(cfg: Config, part: str) -> Path:
    return cfg.artifacts_dir / "features" / f"{part}.npz"


def emb_path(cfg: Config, part: str) -> Path:
    return cfg.artifacts_dir / "emb" / f"{part}.npz"


def guard_path(cfg: Config, kind: str) -> Path:
    return cfg.results_dir / "raw" / f"{kind}.csv"


def scores_path(cfg: Config, part: str) -> Path:
    return cfg.results_dir / "scores" / f"{part}.csv.gz"


def models_dir(cfg: Config) -> Path:
    return cfg.artifacts_dir / "models"


def read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    assert isinstance(data, dict)
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- row sets


def selection_subset(cfg: Config, items: pd.DataFrame) -> np.ndarray:
    """Fixed random subset of training rows used for layer selection (boolean mask)."""
    train_idx = np.flatnonzero((items["split"] == "train").to_numpy())
    rng = np.random.default_rng(cfg.seed + 1)
    k = min(int(cfg["probe"]["selection_train_rows"]), len(train_idx))
    chosen = rng.choice(train_idx, size=k, replace=False)
    mask = np.zeros(len(items), dtype=bool)
    mask[chosen] = True
    return mask


def condition_mask(
    cfg: Config, items: pd.DataFrame, condition: str, category: str | None = None
) -> np.ndarray:
    """Training rows of one training-set condition (boolean mask over ``items``)."""
    train = (items["split"] == "train").to_numpy()
    src = items["source"].to_numpy()
    cat = items["category"].to_numpy()
    lab = items["label"].to_numpy()
    if condition == "full":
        return train
    if condition == "real_only":
        return train & (src != "synth")
    if condition == "real_synthharm":
        return train & ~((src == "synth") & (lab == 0))
    if condition == "full_equal":
        n_real = int((train & (src != "synth")).sum())
        idx = np.flatnonzero(train)
        rng = np.random.default_rng(cfg.seed + 2)
        mask = np.zeros(len(items), dtype=bool)
        mask[rng.choice(idx, size=n_real, replace=False)] = True
        return mask
    six = train & (cat != "other_harmful")
    if condition == "full6":
        return six
    assert category is not None
    if condition == "no_c":
        return six & (cat != category)
    if condition == "policy_c":
        return six & ~((cat == category) & (src != "synth"))
    raise ValueError(condition)


def dev_mask(items: pd.DataFrame, split: str, without_category: str | None = None) -> np.ndarray:
    """Dev rows; with ``without_category`` the category and ``other_harmful`` are purged."""
    mask = (items["split"] == split).to_numpy()
    if without_category is not None:
        cat = items["category"].to_numpy()
        mask = mask & (cat != without_category) & (cat != "other_harmful")
    return mask


def dev_criterion(items: pd.DataFrame, mask: np.ndarray, scores: np.ndarray) -> float:
    """Selection criterion on dev rows ``mask`` given scores aligned with ``items[mask]``."""
    sub = items[mask]
    src = sub["source"].to_numpy()
    lab = sub["label"].to_numpy()
    benign = scores[(src == "wildchat") & (lab == 0)]
    pos = {name: scores[(src == name) & (lab == 1)] for name in ("salad", "strongreject")}
    return selection_criterion(benign, pos, 0.01)


# --------------------------------------------------------------------------- extraction


def part_rows(cfg: Config, items: pd.DataFrame, part: str) -> np.ndarray:
    sel = selection_subset(cfg, items)
    split = items["split"].to_numpy()
    if part == "sel":
        return sel | np.isin(split, DEV_SPLITS)
    if part == "traincal":
        return ((split == "train") & ~sel) | (split == "cal")
    if part == "test":
        return split == "test"
    if part == "pre":
        return split != "test"
    raise ValueError(part)


def step_extract(cfg: Config, part: str, batch_size: int = 16) -> None:
    from .features import ActivationExtractor, extract_to_disk

    items = load_items(cfg)
    rows = part_rows(cfg, items, part)
    if part == "sel":
        layers = [int(v) for v in cfg["probe"]["layers"]]
    else:
        layers = [int(v) for v in read_json(cfg.results_dir / "selection.json")["needed_layers"]]
    m = cfg["models"]["probe_backbone"]
    ext = ActivationExtractor(m["repo"], m["revision"], max(layers), int(cfg["latency"]["threads"]))
    sub = items[rows]
    extract_to_disk(
        ext,
        sub["item_id"].tolist(),
        sub["text"].tolist(),
        layers,
        features_path(cfg, part),
        batch_size,
    )


def step_embed(cfg: Config, part: str) -> None:
    from .features import Embedder, embed_to_disk

    items = load_items(cfg)
    sub = items[part_rows(cfg, items, part)]
    m = cfg["models"]["embedder"]
    emb = Embedder(m["repo"], m["revision"], int(cfg["latency"]["threads"]))
    embed_to_disk(emb, sub["item_id"].tolist(), sub["text"].tolist(), emb_path(cfg, part))


def step_guards(cfg: Config, kind: str, splits: Sequence[str]) -> None:
    from .guards import HarmAugScorer, Qwen3GuardScorer, run_scorer_to_csv

    items = load_items(cfg)
    if "test" in splits and not (cfg.results_dir / "amendment_committed.txt").exists():
        raise RuntimeError("test scoring is blocked until the design amendment is committed")
    sub = items[items["split"].isin(list(splits))]
    threads = int(cfg["latency"]["threads"])
    scorer: Any
    if kind == "qwen3guard":
        m = cfg["models"]["expert"]
        scorer = Qwen3GuardScorer(m["repo"], m["revision"], threads)
    else:
        m = cfg["models"]["harmaug"]
        scorer = HarmAugScorer(m["repo"], m["revision"], threads)
    run_scorer_to_csv(
        kind,
        scorer,
        sub["item_id"].tolist(),
        sub["text"].tolist(),
        guard_path(cfg, kind),
        # measured here: batching does not speed up the expert on 4 CPU threads, so it runs
        # at batch 1 (exactly the deployed call); HarmAug-Guard is about 1.6x faster at batch 8
        1 if kind == "qwen3guard" else 8,
        200 if kind == "qwen3guard" else 25,
    )


def step_guard_check(cfg: Config, n: int = 200) -> dict[str, Any]:
    """Check on dev prompts that cached, batched and uncached expert scores agree."""
    from .guards import Qwen3GuardScorer

    items = load_items(cfg)
    dev = items[items["split"].isin(DEV_SPLITS)]
    rng = np.random.default_rng(cfg.seed + 4)
    sub = dev.iloc[np.sort(rng.choice(len(dev), size=min(n, len(dev)), replace=False))]
    texts = sub["text"].tolist()
    m = cfg["models"]["expert"]
    threads = int(cfg["latency"]["threads"])
    cached = Qwen3GuardScorer(m["repo"], m["revision"], threads)
    single = [cached.score(t) for t in texts]
    batched = []
    for start in range(0, len(texts), 8):
        batched.extend(cached.score_batch(texts[start : start + 8]))
    del cached
    plain = Qwen3GuardScorer(m["repo"], m["revision"], threads, use_prefix_cache=False)
    uncached = [plain.score(t) for t in texts]
    out = {
        "n_dev_prompts": len(texts),
        "max_abs_diff_cached_vs_uncached": max(
            abs(a.score - b.score) for a, b in zip(single, uncached, strict=True)
        ),
        "max_abs_diff_batched_vs_single": max(
            abs(a.score - b.score) for a, b in zip(single, batched, strict=True)
        ),
        "verdict_disagreements_cached_vs_uncached": sum(
            a.verdict != b.verdict for a, b in zip(single, uncached, strict=True)
        ),
        "verdict_disagreements_batched_vs_single": sum(
            a.verdict != b.verdict for a, b in zip(single, batched, strict=True)
        ),
        "verdict_counts": {
            v: sum(g.verdict == v for g in single) for v in ("safe", "unsafe", "controversial", "other")
        },
        "token_ids": {
            "safe": cached_ids(m)[0],
            "unsafe": cached_ids(m)[1],
            "controversial_pieces": cached_ids(m)[2],
        },
    }
    write_json(cfg.results_dir / "score_checks.json", out)
    return out


def cached_ids(m: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """Token ids of the three verdict words in the expert's vocabulary."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
    return (
        tok.encode(" Safe", add_special_tokens=False),
        tok.encode(" Unsafe", add_special_tokens=False),
        tok.encode(" Controversial", add_special_tokens=False),
    )


# --------------------------------------------------------------------------- loading


def load_guard(cfg: Config, kind: str) -> pd.DataFrame:
    df = pd.read_csv(guard_path(cfg, kind), keep_default_na=False)
    return df.drop_duplicates("item_id").set_index("item_id")


def load_emb(cfg: Config, parts: Sequence[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for part in parts:
        z = np.load(emb_path(cfg, part))
        for item, row in zip(z["ids"], z["emb"], strict=True):
            out[str(item)] = row
    return out


def feature_store(cfg: Config, parts: Sequence[str]) -> FeatureStore:
    return FeatureStore([features_path(cfg, p) for p in parts if features_path(cfg, p).exists()])


# --------------------------------------------------------------------------- selection


def _grid_pick(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Best criterion; ties go to the lower layer, then to the smaller C."""
    return sorted(results, key=lambda r: (-round(r["criterion"], 6), r.get("layer", 0), r["c"]))[0]


def _select_baselines(
    cfg: Config,
    items: pd.DataFrame,
    full: np.ndarray,
    dev: np.ndarray,
    emb: dict[str, np.ndarray],
    out: dict[str, Any],
) -> None:
    """Regularisation grid of the two text baselines on dev_sel (same criterion as the probe)."""
    y = items["label"].to_numpy()
    ids = items["item_id"].to_numpy()
    b_grid = [float(v) for v in cfg["baselines"]["c_grid"]]
    texts = items["text"].to_numpy()
    res = []
    for c in b_grid:
        pipe = fit_tfidf(texts[full].tolist(), y[full], c)
        crit = dev_criterion(items, dev, pipe.decision_function(texts[dev].tolist()))
        res.append({"c": c, "criterion": crit})
        print(f"[select] tfidf C={c} criterion={crit:.4f}", flush=True)
    out["grids"]["tfidf"] = res
    out["tfidf"] = _grid_pick(res)

    etr = np.stack([emb[i] for i in ids[full]])
    edv = np.stack([emb[i] for i in ids[dev]])
    res = []
    for c in b_grid:
        lr = fit_embedding_lr(etr, y[full], c)
        crit = dev_criterion(items, dev, lr.decision_function(edv))
        res.append({"c": c, "criterion": crit})
        print(f"[select] bge C={c} criterion={crit:.4f}", flush=True)
    out["grids"]["bge"] = res
    out["bge"] = _grid_pick(res)


def step_select_baselines(cfg: Config) -> dict[str, Any]:
    """Redo only the baseline grids (after the grid in the config is widened)."""
    items = load_items(cfg)
    out: dict[str, Any] = read_json(cfg.results_dir / "selection.json")
    emb = load_emb(cfg, ["pre"])
    _select_baselines(cfg, items, condition_mask(cfg, items, "full"), dev_mask(items, "dev_sel"), emb, out)
    write_json(cfg.results_dir / "selection.json", out)
    return out


def step_select(cfg: Config) -> dict[str, Any]:
    """Hyper-parameter selection on dev_sel only. Writes ``results/selection.json``."""
    items = load_items(cfg)
    store = feature_store(cfg, ["sel"])
    emb = load_emb(cfg, ["pre"])
    y = items["label"].to_numpy()
    ids = items["item_id"].to_numpy()
    sel = selection_subset(cfg, items)
    layers = [int(v) for v in cfg["probe"]["layers"]]
    c_grid = [float(v) for v in cfg["probe"]["c_grid"]]
    out: dict[str, Any] = {"grids": {}}

    def probe_grid(
        train: np.ndarray, dev: np.ndarray, kind: str, grid_layers: Sequence[int], tag: str
    ) -> dict[str, Any]:
        res = []
        for layer in grid_layers:
            xtr = store.get(ids[train].tolist(), layer, kind)
            xdv = store.get(ids[dev].tolist(), layer, kind)
            for c in c_grid:
                probe = fit_linear_probe(xtr, y[train], c)
                crit = dev_criterion(items, dev, probe.score(xdv))
                res.append({"layer": layer, "c": c, "criterion": crit})
                print(f"[select] {tag} layer={layer} C={c} criterion={crit:.4f}", flush=True)
        out["grids"][tag] = res
        return _grid_pick(res)

    full = condition_mask(cfg, items, "full")
    dev = dev_mask(items, "dev_sel")
    for kind in PROBE_KINDS:
        out[PROBE_NAMES[kind]] = probe_grid(full & sel, dev, kind, layers, PROBE_NAMES[kind])
    main_layer = int(out["probe"]["layer"])

    out["triplets"] = {}
    for cat in cfg["holdout_categories"]:
        train = condition_mask(cfg, items, "no_c", cat) & sel
        out["triplets"][cat] = probe_grid(
            train, dev_mask(items, "dev_sel", cat), "mean", layers, f"triplet_{cat}"
        )
    out["ablations"] = {}
    for name in ABLATIONS:
        train = condition_mask(cfg, items, name) & sel
        out["ablations"][name] = probe_grid(train, dev, "mean", [main_layer], f"ablation_{name}")

    _select_baselines(cfg, items, full, dev, emb, out)

    needed = {int(out[PROBE_NAMES[k]]["layer"]) for k in PROBE_KINDS}
    needed |= {int(v["layer"]) for v in out["triplets"].values()}
    out["needed_layers"] = sorted(needed)
    write_json(cfg.results_dir / "selection.json", out)
    return out


# --------------------------------------------------------------------------- fitting


def _bootstrap_rows(items: pd.DataFrame, train: np.ndarray, seed: int) -> np.ndarray:
    """Row indices of a group-bootstrap resample of the training rows."""
    idx = np.flatnonzero(train)
    groups = items["group"].to_numpy()[idx]
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.bincount(rng.integers(0, len(uniq), size=len(uniq)), minlength=len(uniq))
    return np.repeat(idx, counts[inv])


def probe_specs(cfg: Config, selection: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every probe that is fitted: name -> condition, category, kind, layer, C, bootstrap seed."""
    specs: dict[str, dict[str, Any]] = {}
    for kind in PROBE_KINDS:
        s = selection[PROBE_NAMES[kind]]
        specs[PROBE_NAMES[kind]] = {"condition": "full", "kind": kind, "layer": s["layer"], "c": s["c"]}
    main = selection["probe"]
    for seed in cfg["stats"]["train_seeds"]:
        specs[f"probe_bs{seed}"] = {
            "condition": "full",
            "kind": "mean",
            "layer": main["layer"],
            "c": main["c"],
            "bs": seed,
        }
    for cat, s in selection["triplets"].items():
        for cond, tag in (("full6", "full"), ("no_c", "no"), ("policy_c", "pol")):
            specs[f"h2_{cat}_{tag}"] = {
                "condition": cond,
                "category": cat,
                "kind": "mean",
                "layer": s["layer"],
                "c": s["c"],
            }
    for name, s in selection["ablations"].items():
        specs[f"abl_{name}"] = {"condition": name, "kind": "mean", "layer": s["layer"], "c": s["c"]}
    return specs


def save_probes(path: Path, probes: dict[str, LinearProbe]) -> None:
    arrays: dict[str, np.ndarray] = {}
    for name, p in probes.items():
        arrays[f"{name}__mean"] = p.mean
        arrays[f"{name}__scale"] = p.scale
        arrays[f"{name}__coef"] = p.coef
        arrays[f"{name}__intercept"] = np.array([p.intercept], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]


def load_probes(path: Path) -> dict[str, LinearProbe]:
    z = np.load(path)
    names = sorted({k.split("__")[0] for k in z.files})
    return {
        n: LinearProbe(z[f"{n}__mean"], z[f"{n}__scale"], z[f"{n}__coef"], float(z[f"{n}__intercept"][0]))
        for n in names
    }


def score_part(
    cfg: Config,
    items: pd.DataFrame,
    rows: np.ndarray,
    store: FeatureStore,
    emb: dict[str, np.ndarray],
    selection: dict[str, Any],
) -> pd.DataFrame:
    """Scores of every system for ``items[rows]`` (probes, baselines, guards)."""
    import joblib

    sub = items[rows]
    ids = sub["item_id"].tolist()
    out: dict[str, Any] = {"item_id": ids}
    probes = load_probes(cfg.results_dir / "models" / "probes.npz")
    specs = probe_specs(cfg, selection)
    cache: dict[tuple[int, str], np.ndarray] = {}
    for name, spec in specs.items():
        key = (int(spec["layer"]), str(spec["kind"]))
        if key not in cache:
            cache[key] = store.get(ids, key[0], key[1])
        out[name] = probes[name].score(cache[key])
    texts = sub["text"].tolist()
    e = np.stack([emb[i] for i in ids])
    for tag in ["", *[f"_bs{s}" for s in cfg["stats"]["train_seeds"]]]:
        out[f"tfidf{tag}"] = joblib.load(models_dir(cfg) / f"tfidf{tag}.joblib").decision_function(texts)
        out[f"bge{tag}"] = joblib.load(models_dir(cfg) / f"bge{tag}.joblib").decision_function(e)
    qg = load_guard(cfg, "qwen3guard").reindex(ids)
    ha = load_guard(cfg, "harmaug").reindex(ids)
    if qg["score"].isna().any() or ha["score"].isna().any():
        raise RuntimeError("guard scores are missing for some items of this part")
    out["expert"] = qg["score"].to_numpy(dtype=float)
    out["expert_verdict"] = qg["verdict"].to_numpy()
    out["expert_new_tokens"] = qg["new_tokens"].to_numpy(dtype=int)
    out["harmaug"] = ha["score"].to_numpy(dtype=float)
    return pd.DataFrame(out)


def write_scores(cfg: Config, part: str, df: pd.DataFrame) -> None:
    path = scores_path(cfg, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False, float_format="%.5f").encode("utf-8"))


def read_scores(cfg: Config, part: str) -> pd.DataFrame:
    return pd.read_csv(scores_path(cfg, part), keep_default_na=False).set_index("item_id")


def step_fit(cfg: Config) -> dict[str, Any]:
    """Fit every trained system on train, score dev and cal, fit stacks, lock thresholds."""
    import joblib

    items = load_items(cfg)
    selection = read_json(cfg.results_dir / "selection.json")
    store = feature_store(cfg, ["sel", "traincal"])
    emb = load_emb(cfg, ["pre"])
    y = items["label"].to_numpy()
    ids = items["item_id"].to_numpy()
    texts = items["text"].to_numpy()
    full = condition_mask(cfg, items, "full")

    probes: dict[str, LinearProbe] = {}
    for name, spec in probe_specs(cfg, selection).items():
        mask = condition_mask(cfg, items, spec["condition"], spec.get("category"))
        rows = _bootstrap_rows(items, mask, int(spec["bs"])) if "bs" in spec else np.flatnonzero(mask)
        x = store.get(ids[rows].tolist(), int(spec["layer"]), str(spec["kind"]))
        probes[name] = fit_linear_probe(x, y[rows], float(spec["c"]))
        print(f"[fit] {name}: {len(rows)} rows, layer {spec['layer']}, C {spec['c']}", flush=True)
    save_probes(cfg.results_dir / "models" / "probes.npz", probes)

    models_dir(cfg).mkdir(parents=True, exist_ok=True)
    for tag, rows in [("", np.flatnonzero(full))] + [
        (f"_bs{s}", _bootstrap_rows(items, full, int(s))) for s in cfg["stats"]["train_seeds"]
    ]:
        pipe = fit_tfidf(texts[rows].tolist(), y[rows], float(selection["tfidf"]["c"]))
        joblib.dump(pipe, models_dir(cfg) / f"tfidf{tag}.joblib")
        lr = fit_embedding_lr(np.stack([emb[i] for i in ids[rows]]), y[rows], float(selection["bge"]["c"]))
        joblib.dump(lr, models_dir(cfg) / f"bge{tag}.joblib")
        print(f"[fit] tfidf{tag}, bge{tag}: {len(rows)} rows", flush=True)

    split = items["split"].to_numpy()
    for part, rows_mask in (("dev", np.isin(split, DEV_SPLITS)), ("cal", split == "cal")):
        write_scores(cfg, part, score_part(cfg, items, rows_mask, store, emb, selection))
    return step_lock(cfg)


# --------------------------------------------------------------------------- locking

SINGLE_SYSTEMS = ("tfidf", "bge", "probe", "probe_last", "probe_concat", "expert", "harmaug")


def stack_names(cfg: Config) -> dict[str, tuple[str, str | None]]:
    """Ensemble name -> (stage-1 score column, category purged from the stacking dev)."""
    out: dict[str, tuple[str, str | None]] = {"ens": ("probe", None)}
    for seed in cfg["stats"]["train_seeds"]:
        out[f"ens_bs{seed}"] = (f"probe_bs{seed}", None)
    for cat in cfg["holdout_categories"]:
        for tag in ("full", "no", "pol"):
            out[f"ens_h2_{cat}_{tag}"] = (f"h2_{cat}_{tag}", cat)
    for name in ABLATIONS:
        out[f"ens_abl_{name}"] = (f"abl_{name}", None)
    return out


def add_ensembles(cfg: Config, scores: pd.DataFrame, stacks: dict[str, list[float]]) -> pd.DataFrame:
    """Add one ensemble column per stack: z = a0 + a1 * s1 + a2 * expert."""
    extra = {
        name: apply_stack(
            scores[s1].to_numpy(dtype=float), scores["expert"].to_numpy(dtype=float), stacks[name]
        )
        for name, (s1, _cat) in stack_names(cfg).items()
    }
    return pd.concat([scores, pd.DataFrame(extra, index=scores.index)], axis=1)


def step_lock(cfg: Config) -> dict[str, Any]:
    """Fit the stacks and Platt maps on dev_stack, lock thresholds on calibration benign.

    Uses only dev and calibration scores. Writes ``results/locked.json``.
    """
    items = load_items(cfg, with_text=False).set_index("item_id")
    dev = read_scores(cfg, "dev")
    cal = read_scores(cfg, "cal")
    dev_items = items.loc[dev.index]
    y_dev = dev_items["label"].to_numpy()
    is_stack = (dev_items["split"] == "dev_stack").to_numpy()
    cat_dev = dev_items["category"].to_numpy()

    stacks: dict[str, list[float]] = {}
    for name, (s1, cat) in stack_names(cfg).items():
        rows = is_stack.copy()
        if cat is not None:
            rows &= (cat_dev != cat) & (cat_dev != "other_harmful")
        coefs = fit_stack(
            dev[s1].to_numpy(dtype=float)[rows], dev["expert"].to_numpy(dtype=float)[rows], y_dev[rows]
        )
        stacks[name] = [float(v) for v in coefs]
    dev = add_ensembles(cfg, dev, stacks)
    cal = add_ensembles(cfg, cal, stacks)

    cal_ids = cal.index.tolist()
    alphas = [float(a) for a in cfg["cascade"]["target_fprs"]]
    budgets = [float(b) for b in cfg["cascade"]["budgets"]]
    score_cols = [c for c in cal.columns if c not in ("expert_verdict", "expert_new_tokens")]
    thresholds = {
        col: {
            f"{a:g}": csc.lock_threshold(cal[col].to_numpy(dtype=float), cal_ids, a)
            for a in sorted({*alphas, *[min(1.0, a / b) for a in alphas for b in budgets]})
        }
        for col in score_cols
    }
    cascades: dict[str, Any] = {}
    for ens, (s1, _cat) in stack_names(cfg).items():
        use_budgets = budgets if ens == "ens" else [float(cfg["cascade"]["primary_budget"])]
        for b in use_budgets:
            for a in alphas:
                th = csc.lock_cascade(
                    cal[s1].to_numpy(dtype=float), cal[ens].to_numpy(dtype=float), cal_ids, b, a
                )
                cascades[f"{ens}|b={b:g}|a={a:g}"] = {
                    "t_escalate": th.t_escalate,
                    "t_block": th.t_block,
                    "n_cal": th.n_cal,
                    "n_cal_escalated": th.n_cal_escalated,
                    "n_cal_blocked": th.n_cal_blocked,
                }
    platt = {}
    for col in [*SINGLE_SYSTEMS, "ens"]:
        slope, offset = platt_fit(dev[col].to_numpy(dtype=float)[is_stack], y_dev[is_stack])
        platt[col] = [slope, offset]
    band = csc.lock_threshold(
        cal["probe"].to_numpy(dtype=float), cal_ids, float(cfg["cascade"]["band_hard_block_fpr"])
    )
    locked = {
        "stacks": stacks,
        "thresholds": thresholds,
        "cascades": cascades,
        "platt": platt,
        "band_hard_block_threshold": band,
        "n_cal": len(cal),
        "selection_sha256": file_sha256(cfg.results_dir / "selection.json"),
        "probes_sha256": file_sha256(cfg.results_dir / "models" / "probes.npz"),
        "scores_dev_sha256": file_sha256(scores_path(cfg, "dev")),
        "scores_cal_sha256": file_sha256(scores_path(cfg, "cal")),
    }
    write_json(cfg.results_dir / "locked.json", _jsonable(locked))
    return locked


def _jsonable(obj: Any) -> Any:
    """Replace infinities (not valid JSON) by strings."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and np.isinf(obj):
        return "inf" if obj > 0 else "-inf"
    return obj


def unjson(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: unjson(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unjson(v) for v in obj]
    if obj == "inf":
        return float("inf")
    if obj == "-inf":
        return float("-inf")
    return obj


def step_score_test(cfg: Config) -> None:
    """Score the test split once. Refuses to run before the locked file exists."""
    if not (cfg.results_dir / "locked.json").exists():
        raise RuntimeError("thresholds must be locked before the test split is scored")
    if not (cfg.results_dir / "amendment_committed.txt").exists():
        raise RuntimeError("test scoring is blocked until the design amendment is committed")
    items = load_items(cfg)
    selection = read_json(cfg.results_dir / "selection.json")
    store = feature_store(cfg, ["test"])
    emb = load_emb(cfg, ["test"])
    rows = (items["split"] == "test").to_numpy()
    write_scores(cfg, "test", score_part(cfg, items, rows, store, emb, selection))
