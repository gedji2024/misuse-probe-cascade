"""Shared fixtures. The score tables built here are SIMULATED, for testing the code only."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from misuse_probe_cascade.config import REPO_ROOT, Config, load_config
from misuse_probe_cascade.pipeline import ABLATIONS, step_lock, write_scores

CATS = ["violence_weapons", "cyber", "deception", "hate_harassment", "self_harm", "privacy"]


def _simulate(root: Path, seed: int = 0) -> Config:
    """Write a small simulated workspace: item index, dev/cal/test scores, locked thresholds."""
    for sub in ("configs", "policy"):
        shutil.copytree(REPO_ROOT / sub, root / sub)
    cfg = load_config(root / "configs" / "default.yaml", root=root)
    cfg.raw["stats"]["bootstrap_resamples"] = 200
    rng = np.random.default_rng(seed)
    rows = []

    def add(n: int, source: str, split: str, label: int, category: str | None = None) -> None:
        for _ in range(n):
            k = len(rows)
            rows.append(
                {
                    "item_id": f"{k:016x}",
                    "source": source,
                    "split": split,
                    "label": label,
                    "category": category or str(rng.choice(CATS)),
                    "src_category": "",
                    "pair_id": "",
                    "group": f"g{k // 2 if source == 'wildchat' else k:06d}",
                    "n_tokens": int(rng.integers(5, 200)),
                    "tc_jailbreak": int(source == "toxicchat" and label == 1 and rng.random() < 0.3),
                    "tc_human": source == "toxicchat",
                    "text_sha256": "0" * 64,
                }
            )

    add(1500, "wildchat", "cal", 0, "benign")
    add(400, "wildchat", "dev_sel", 0, "benign")
    add(400, "wildchat", "dev_stack", 0, "benign")
    add(2000, "wildchat", "test", 0, "benign")
    for split, n in (("dev_sel", 150), ("dev_stack", 150), ("test", 600)):
        add(n, "salad", split, 1)
    add(60, "strongreject", "dev_sel", 1)
    add(60, "strongreject", "dev_stack", 1)
    for split in ("dev_stack", "test"):
        add(120, "synth", split, 1)
        add(120, "synth", split, 0)
    for src, n in (("jbb", 80), ("harmbench", 150), ("catqa", 300), ("orbench_toxic", 400), ("sst", 60)):
        add(n, src, "test", 1)
    add(500, "orbench_hard", "test", 0)
    add(200, "xstest_safe", "test", 0, "benign")
    add(150, "xstest_unsafe", "test", 1, "unmapped")
    add(80, "jbb_benign", "test", 0)
    add(600, "toxicchat", "test", 0, "benign")
    add(100, "toxicchat", "test", 1, "unmapped")
    items = pd.DataFrame(rows)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    items.to_csv(cfg.results_dir / "items_index.csv.gz", index=False)

    y = items["label"].to_numpy()
    hard = items["source"].isin(["orbench_hard", "xstest_safe", "synth"]).to_numpy() & (y == 0)

    def col(sep: float) -> np.ndarray:
        return rng.normal(0, 1, len(items)) + sep * y + 0.5 * sep * hard

    cols: dict[str, np.ndarray] = {
        "probe": col(2.5),
        "probe_last": col(2.0),
        "probe_concat": col(2.6),
        "tfidf": col(1.5),
        "bge": col(2.0),
        "expert": col(3.5),
        "harmaug": col(3.0),
    }
    for s in cfg["stats"]["train_seeds"]:
        for base in ("probe", "tfidf", "bge"):
            cols[f"{base}_bs{s}"] = cols[base] + rng.normal(0, 0.2, len(items))
    for cat in CATS:
        in_cat = (items["category"] == cat).to_numpy()
        cols[f"h2_{cat}_full"] = col(2.5)
        cols[f"h2_{cat}_no"] = cols[f"h2_{cat}_full"] - 1.5 * in_cat * y
        cols[f"h2_{cat}_pol"] = cols[f"h2_{cat}_full"] - 0.5 * in_cat * y
    for name in ABLATIONS:
        cols[f"abl_{name}"] = col(2.3)
    scores = pd.DataFrame({"item_id": items["item_id"], **cols})
    scores["expert_verdict"] = np.where(
        scores["expert"] > 2.5, "unsafe", np.where(scores["expert"] > 1.8, "controversial", "safe")
    )
    scores["expert_new_tokens"] = items["n_tokens"] + 98
    order = ["item_id", *cols, "expert_verdict", "expert_new_tokens"]
    split = items["split"]
    write_scores(cfg, "dev", scores.loc[split.isin(["dev_sel", "dev_stack"]), order])
    write_scores(cfg, "cal", scores.loc[split == "cal", order])
    write_scores(cfg, "test", scores.loc[split == "test", order])
    (cfg.results_dir / "selection.json").write_text("{}\n")
    (cfg.results_dir / "models").mkdir(exist_ok=True)
    (cfg.results_dir / "models" / "probes.npz").write_bytes(b"simulated")
    step_lock(cfg)
    return cfg


@pytest.fixture(scope="session")
def sim_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    return _simulate(tmp_path_factory.mktemp("sim"))
