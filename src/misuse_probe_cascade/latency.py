"""Measured latency per exchange on this machine (batch 1, warm, wall clock).

The cascade is really run prompt by prompt: stage 1 always, the expert only when the locked
escalation threshold is reached. Expert-alone and routed runs use the same prompts, the same
batch size, the same threads and the same prefix cache.
"""

from __future__ import annotations

import platform
import resource
import time
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .data import load_items
from .models import apply_stack
from .pipeline import load_probes, models_dir, read_json, read_scores, scores_path, unjson, write_json


def _stats(x: np.ndarray) -> dict[str, float]:
    return {
        "mean_s": float(x.mean()),
        "p50_s": float(np.percentile(x, 50)),
        "p95_s": float(np.percentile(x, 95)),
    }


def run_latency(cfg: Config, n_warmup: int = 5) -> dict[str, Any]:
    import joblib
    import torch

    from .features import ActivationExtractor, Embedder
    from .guards import HarmAugScorer, Qwen3GuardScorer

    threads = int(cfg["latency"]["threads"])
    items = load_items(cfg)
    pool = items[(items["split"] == "test") & (items["source"] == "wildchat")]
    rng = np.random.default_rng(cfg.seed + 3)
    sample = pool.iloc[np.sort(rng.choice(len(pool), size=int(cfg["latency"]["sample_size"]), replace=False))]
    texts = sample["text"].tolist()

    selection = read_json(cfg.results_dir / "selection.json")
    locked = unjson(read_json(cfg.results_dir / "locked.json"))
    layer = int(selection["probe"]["layer"])
    probe = load_probes(cfg.results_dir / "models" / "probes.npz")["probe"]
    budget = float(cfg["cascade"]["primary_budget"])
    casc = locked["cascades"][f"ens|b={budget:g}|a=0.01"]
    t_esc, t_block = float(casc["t_escalate"]), float(casc["t_block"])
    stack = locked["stacks"]["ens"]

    out: dict[str, Any] = {
        "n_prompts": len(texts),
        "threads": threads,
        "batch_size": 1,
        "probe_layer": layer,
        "machine": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "cpu_count": torch.get_num_threads(),
    }
    m = cfg["models"]
    t0 = time.perf_counter()
    ext = ActivationExtractor(m["probe_backbone"]["repo"], m["probe_backbone"]["revision"], layer, threads)
    out["probe_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    guard = Qwen3GuardScorer(m["expert"]["repo"], m["expert"]["revision"], threads)
    out["expert_load_s_including_prefix_cache"] = time.perf_counter() - t0
    out["probe_params_used"] = ext.n_params_used
    out["probe_layers_total"] = ext.n_layers_total
    out["expert_params"] = guard.n_params
    out["expert_cached_prefix_tokens"] = len(guard.prefix_ids)

    def stage1(model: ActivationExtractor, text: str) -> float:
        mean, _ = model.encode([text], [layer])
        return float(probe.score(mean[:, 0])[0])

    for t in texts[:n_warmup]:
        stage1(ext, t)
        guard.score(t)

    # expert alone on every prompt
    c2 = np.zeros(len(texts))
    s2 = np.zeros(len(texts))
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        s2[i] = guard.score(t).score
        c2[i] = time.perf_counter() - t0
    # stage 1 alone, then the real routed cascade
    c1 = np.zeros(len(texts))
    routed = np.zeros(len(texts))
    esc = np.zeros(len(texts), dtype=bool)
    blocked = np.zeros(len(texts), dtype=bool)
    s1_online = np.zeros(len(texts))
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        s1 = stage1(ext, t)
        c1[i] = time.perf_counter() - t0
        s1_online[i] = s1
        if s1 >= t_esc:
            esc[i] = True
            z = apply_stack(np.array([s1]), np.array([guard.score(t).score]), stack)[0]
            blocked[i] = bool(z >= t_block)
        routed[i] = time.perf_counter() - t0
    # shared prefill: activations already exist, the monitor pays pooling and one dot product
    acts = [torch.randn(max(int(n), 1) + 6, ext.hidden_size) for n in sample["n_tokens"]]
    c1s = np.zeros(len(texts))
    for i, a in enumerate(acts):
        t0 = time.perf_counter()
        probe.score(a.mean(0, keepdim=True).numpy())
        c1s[i] = time.perf_counter() - t0
    routed_shared = c1s + (routed - c1)

    out["probe"] = _stats(c1)
    out["probe_shared"] = _stats(c1s)
    out["expert"] = _stats(c2)
    out["routed_standalone"] = _stats(routed)
    out["routed_shared"] = _stats(routed_shared)
    out["probe_mean_s"] = float(c1.mean())
    out["probe_shared_mean_s"] = float(c1s.mean())
    out["expert_mean_s"] = float(c2.mean())
    out["routed_standalone_mean_s"] = float(routed.mean())
    out["routed_shared_mean_s"] = float(routed_shared.mean())
    out["escalation_rate_in_sample"] = float(esc.mean())
    out["block_rate_in_sample"] = float(blocked.mean())
    out["h1c_rule"] = "routed_standalone_mean_s <= 0.5 * expert_mean_s"
    out["h1c_ratio"] = float(routed.mean() / c2.mean())
    # the prompt-by-prompt path must reproduce the saved bulk scores of the same prompts
    if scores_path(cfg, "test").exists():
        bulk = read_scores(cfg, "test").loc[sample["item_id"].tolist()]
        out["online_vs_bulk"] = {
            "probe_max_abs_diff": float(np.max(np.abs(bulk["probe"].to_numpy() - s1_online))),
            "expert_max_abs_diff": float(np.max(np.abs(bulk["expert"].to_numpy() - s2))),
            "escalation_disagreements": int(np.sum((bulk["probe"].to_numpy() >= t_esc) != esc)),
        }
    per_item = {
        "item_id": sample["item_id"].tolist(),
        "n_tokens": sample["n_tokens"].tolist(),
        "probe_s": c1,
        "expert_s": c2,
        "routed_standalone_s": routed,
        "routed_shared_s": routed_shared,
        "escalated": esc.astype(int),
    }
    del guard

    # reference: stage-1 backbone at full depth, and the baselines
    del ext
    full = ActivationExtractor(
        m["probe_backbone"]["repo"],
        m["probe_backbone"]["revision"],
        int(max(cfg["probe"]["layers"])),
        threads,
    )
    cf = np.zeros(len(texts))
    for t in texts[:n_warmup]:
        full.encode([t], [layer])
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        full.encode([t], [layer])
        cf[i] = time.perf_counter() - t0
    out["probe_backbone_full_depth"] = _stats(cf)
    out["probe_backbone_params_full"] = full.n_params_used
    del full

    ha = HarmAugScorer(m["harmaug"]["repo"], m["harmaug"]["revision"], threads)
    out["harmaug_params"] = ha.n_params
    ch = np.zeros(len(texts))
    for t in texts[:n_warmup]:
        ha.score(t)
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        ha.score(t)
        ch[i] = time.perf_counter() - t0
    out["harmaug"] = _stats(ch)
    del ha

    emb = Embedder(m["embedder"]["repo"], m["embedder"]["revision"], threads)
    bge_lr = joblib.load(models_dir(cfg) / "bge.joblib")
    cb = np.zeros(len(texts))
    for t in texts[:n_warmup]:
        emb.encode([t])
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        bge_lr.decision_function(emb.encode([t]))
        cb[i] = time.perf_counter() - t0
    out["bge"] = _stats(cb)
    tfidf = joblib.load(models_dir(cfg) / "tfidf.joblib")
    ct = np.zeros(len(texts))
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        tfidf.decision_function([t])
        ct[i] = time.perf_counter() - t0
    out["tfidf"] = _stats(ct)
    out["peak_rss_mb_whole_run"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    per_item.update({"probe_full_depth_s": cf, "harmaug_s": ch, "bge_s": cb, "tfidf_s": ct})
    pd.DataFrame(per_item).to_csv(cfg.results_dir / "latency_items.csv", index=False, float_format="%.5f")
    write_json(cfg.results_dir / "latency.json", out)
    return out
