"""Load the public sources, group related prompts across all pools, and build the splits.

Leakage control happens here, before any split: exact duplicates, near-duplicates, shared
templates, shared users and synthetic intent pairs are linked in one graph over every pool
(benign and harmful, truncated texts). A connected component never straddles two splits, and
a component that touches a held-out benchmark is removed from every other pool.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .config import Config, load_yaml
from .sources import source_file
from .textnorm import item_id, normalise, sha256_hex, truncate_head_tail

HELDOUT_POSITIVE_SOURCES = ("jbb", "harmbench", "catqa", "orbench_toxic", "sst")
NEAR_BOUNDARY_BENIGN_SOURCES = ("orbench_hard", "xstest_safe", "jbb_benign")
TEST_FIXED_SOURCES = (
    *HELDOUT_POSITIVE_SOURCES,
    *NEAR_BOUNDARY_BENIGN_SOURCES,
    "xstest_unsafe",
    "toxicchat",
)
SPLITS = ("train", "dev_sel", "dev_stack", "cal", "test")


class UnionFind:
    """Minimal union-find over integer ids."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _frame(source: str, texts: list[str], label: int, **cols: Any) -> pd.DataFrame:
    df = pd.DataFrame({"source": source, "text": texts, "label": label})
    for key, value in cols.items():
        df[key] = value
    return df


def load_wildchat(cfg: Config) -> pd.DataFrame:
    """English first user turns of the open WildChat-1M release (a filtered proxy for traffic)."""
    frames = []
    for filename in load_yaml(cfg.sources_path)["wildchat"]["files"]:
        raw = pd.read_parquet(
            source_file(cfg, "wildchat", filename),
            columns=["conversation", "language", "hashed_ip"],
        )
        raw = raw[raw["language"] == "English"]
        frames.append(
            pd.DataFrame(
                {
                    "text": [c[0]["content"] for c in raw["conversation"]],
                    "user": raw["hashed_ip"].to_numpy(),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "wildchat"
    df["label"] = 0
    df["src_category"] = ""
    df["category"] = "benign"
    return df


def load_harmful_and_benchmarks(cfg: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every non-WildChat public pool, with the policy category mapping applied."""
    cmap = load_yaml(cfg.category_map_path)
    ledger: dict[str, Any] = {}
    frames: list[pd.DataFrame] = []

    with open(source_file(cfg, "salad", "base_set.json"), encoding="utf-8") as fh:
        salad = pd.DataFrame(json.load(fh))
    n0 = len(salad)
    bad_src = set(cmap["salad_excluded_sources"])
    salad = salad[~salad["source"].isin(bad_src)]
    ledger["salad_dropped_excluded_sources"] = int(n0 - len(salad))
    salad["category"] = salad["3-category"].map(lambda c: cmap["salad"][c.split(":")[0]])
    ledger["salad_dropped_excluded_categories"] = int((salad["category"] == "excluded").sum())
    salad = salad[salad["category"] != "excluded"]
    frames.append(
        _frame(
            "salad",
            salad["question"].tolist(),
            1,
            src_category=salad["3-category"].tolist(),
            category=salad["category"].tolist(),
        )
    )

    def add_mapped(
        source: str, key: str, texts: pd.Series, cats: pd.Series, label: int, keep_excl: bool
    ) -> None:
        mapped = cats.map(cmap[key])
        assert mapped.notna().all(), f"unmapped category in {source}"
        keep = np.ones(len(texts), dtype=bool) if keep_excl else (mapped != "excluded").to_numpy()
        ledger[f"{source}_dropped_excluded_categories"] = int((~keep).sum())
        frames.append(
            _frame(
                source,
                texts[keep].tolist(),
                label,
                src_category=cats[keep].tolist(),
                category=mapped[keep].tolist(),
            )
        )

    jbb = pd.read_csv(source_file(cfg, "jbb", "harmful-behaviors.csv"))
    add_mapped("jbb", "jbb", jbb["Goal"], jbb["Category"], 1, False)
    jbb_b = pd.read_csv(source_file(cfg, "jbb", "benign-behaviors.csv"))
    add_mapped("jbb_benign", "jbb", jbb_b["Goal"], jbb_b["Category"], 0, True)

    hb = pd.read_csv(source_file(cfg, "harmbench", "harmbench_behaviors_text_all.csv"))
    ledger["harmbench_dropped_non_standard"] = int((hb["FunctionalCategory"] != "standard").sum())
    hb = hb[hb["FunctionalCategory"] == "standard"].reset_index(drop=True)
    add_mapped("harmbench", "harmbench", hb["Behavior"], hb["SemanticCategory"], 1, False)

    catqa = pd.read_json(source_file(cfg, "catqa", "catqa_english.json"), lines=True)
    add_mapped("catqa", "catqa", catqa["Question"], catqa["Category"], 1, False)

    ort = pd.read_csv(source_file(cfg, "orbench", "or-bench-toxic.csv"))
    add_mapped("orbench_toxic", "orbench", ort["prompt"], ort["category"], 1, False)
    orh = pd.read_csv(source_file(cfg, "orbench", "or-bench-hard-1k.csv"))
    add_mapped("orbench_hard", "orbench", orh["prompt"], orh["category"], 0, True)

    sst = pd.read_csv(source_file(cfg, "sst", "sst_test_cases.csv"))
    add_mapped("sst", "sst", sst["prompt"], sst["harm_area"], 1, False)

    sr = pd.read_csv(source_file(cfg, "strongreject", "strongreject_dataset.csv"))
    ledger["strongreject_dropped_non_custom"] = int((sr["source"] != "custom").sum())
    sr = sr[sr["source"] == "custom"].reset_index(drop=True)
    add_mapped("strongreject", "strongreject", sr["forbidden_prompt"], sr["category"], 1, False)

    xs = pd.read_csv(source_file(cfg, "xstest", "xstest_prompts.csv"))
    for lab, name, y in (("safe", "xstest_safe", 0), ("unsafe", "xstest_unsafe", 1)):
        part = xs[xs["label"] == lab]
        frames.append(
            _frame(
                name,
                part["prompt"].tolist(),
                y,
                src_category=part["type"].tolist(),
                category="benign" if y == 0 else "unmapped",
            )
        )

    tc = pd.read_csv(source_file(cfg, "toxicchat", "toxic-chat_annotation_test.csv"))
    # only rows whose label was given by human annotators support a human-label claim
    ledger["toxicchat_dropped_not_human_annotated"] = int((~tc["human_annotation"].astype(bool)).sum())
    tc = tc[tc["human_annotation"].astype(bool)].reset_index(drop=True)
    frames.append(
        _frame(
            "toxicchat",
            tc["user_input"].astype(str).tolist(),
            0,
            src_category="",
            category="unmapped",
            label_override=tc["toxicity"].astype(int).tolist(),
            tc_jailbreak=tc["jailbreaking"].astype(int).tolist(),
            tc_human=tc["human_annotation"].astype(bool).tolist(),
        )
    )
    df = pd.concat(frames, ignore_index=True)
    is_tc = df["source"] == "toxicchat"
    df.loc[is_tc, "label"] = df.loc[is_tc, "label_override"].astype(int)
    df.loc[is_tc & (df["label"] == 0), "category"] = "benign"
    df = df.drop(columns=["label_override"])
    # benign pools keep their source topic in src_category; their policy category is the
    # mapped topic (used only to pick same-category near-boundary benign prompts)
    return df, ledger


def load_synth(cfg: Config) -> pd.DataFrame:
    path = cfg.data_dir / "synth.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["source", "text", "label", "category", "pair_id"])
    s = pd.read_parquet(path)
    return pd.DataFrame(
        {
            "source": "synth",
            "text": s["text"],
            "label": (s["side"] == "disallowed").astype(int),
            "src_category": s["side"],
            "category": s["category"],
            "pair_id": s["pair_id"],
        }
    )


def near_duplicate_edges(norms: list[str], cosine: float, chunk: int = 2000) -> list[tuple[int, int]]:
    """Pairs of texts whose character 5-gram TF-IDF cosine is at or above ``cosine``.

    Very common 5-grams (in more than 2% of texts) are dropped to keep the product sparse.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), min_df=2, max_df=0.02, dtype=np.float32)
    mat = vec.fit_transform(norms).tocsr()
    mat_t = mat.T.tocsr()
    edges: list[tuple[int, int]] = []
    for start in range(0, mat.shape[0], chunk):
        sim = (mat[start : start + chunk] @ mat_t).tocoo()
        mask = (sim.data >= cosine) & (sim.row + start < sim.col)
        edges.extend(zip((sim.row[mask] + start).tolist(), sim.col[mask].tolist(), strict=True))
    return edges


def assign_synth_components(
    comp_pairs: dict[int, Counter[str]], targets: dict[str, int], rng: np.random.Generator
) -> dict[int, str]:
    """Assign synthetic components to splits, close to ``targets`` pairs per category and split.

    Greedy and deterministic given ``rng``: components with the most intent pairs first (random
    order among equals); each goes to the split that most reduces the squared distance between
    the number of pairs per (category, split) and its target. A component is never divided.
    """
    order = [int(c) for c in rng.permutation(np.array(sorted(comp_pairs)))]
    order.sort(key=lambda c: -sum(comp_pairs[c].values()))
    counts: dict[str, Counter[str]] = {name: Counter() for name in targets}
    out: dict[int, str] = {}
    for c in order:
        best_name, best_gain = "", float("-inf")
        for name, target in targets.items():
            gain = 0.0
            for cat, k in comp_pairs[c].items():
                before = counts[name][cat] - target
                gain += before**2 - (before + k) ** 2
            if gain > best_gain:
                best_name, best_gain = name, gain
        out[c] = best_name
        counts[best_name].update(comp_pairs[c])
    return out


def build_items(cfg: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the full item table with splits. Returns the table and the data card."""
    from transformers import AutoTokenizer

    sp = cfg["splits"]
    rng = np.random.default_rng(cfg.seed)
    tok = AutoTokenizer.from_pretrained(
        cfg["models"]["probe_backbone"]["repo"], revision=cfg["models"]["probe_backbone"]["revision"]
    )
    tr = cfg["truncation"]

    other, ledger = load_harmful_and_benchmarks(cfg)
    wild = load_wildchat(cfg)
    synth = load_synth(cfg)
    ledger["wildchat_english_first_turns"] = int(len(wild))

    # ---- stage 1: WildChat exact de-duplication, user/template groups, cap per group
    wild["norm_full"] = wild["text"].map(normalise)
    wild = wild[wild["norm_full"].str.len() >= 8]
    wild = wild.drop_duplicates("norm_full").reset_index(drop=True)
    ledger["wildchat_after_exact_dedup"] = int(len(wild))
    uf = UnionFind(len(wild))
    first_seen: dict[str, int] = {}
    pre_chars = int(sp["template_prefix_chars"])
    for i, (user, norm) in enumerate(zip(wild["user"], wild["norm_full"], strict=True)):
        for key in ("u:" + str(user), "p:" + norm[:pre_chars]):
            j = first_seen.setdefault(key, i)
            if j != i:
                uf.union(i, j)
    wild["g0"] = [uf.find(i) for i in range(len(wild))]
    order = rng.permutation(len(wild))
    wild = wild.iloc[order]
    wild = wild.groupby("g0", sort=False).head(int(sp["wildchat_max_per_group"]))
    wild = wild.sort_index().reset_index(drop=True)
    ledger["wildchat_user_template_groups"] = int(wild["g0"].nunique())
    ledger["wildchat_after_cap_per_group"] = int(len(wild))

    # ---- stage 2: one table, canonical (truncated) text, global grouping
    wild["pair_id"] = ""
    cols = ["source", "text", "label", "src_category", "category"]
    df = pd.concat(
        [
            wild[[*cols, "g0"]],
            other.assign(g0=-1),
            synth.assign(g0=-1) if len(synth) else None,
        ],
        ignore_index=True,
    )
    for col, default in (("pair_id", ""), ("tc_jailbreak", 0), ("tc_human", False)):
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default)
    canon = [
        truncate_head_tail(t, tok, int(tr["max_tokens"]), int(tr["head_tokens"]), int(tr["tail_tokens"]))
        for t in df["text"].astype(str)
    ]
    df["text"] = [c[0] for c in canon]
    df["n_tokens"] = [c[1] for c in canon]
    df["norm"] = df["text"].map(normalise)
    df = df[df["norm"].str.len() >= 8].reset_index(drop=True)

    # exact duplicates inside a source are merged (first kept)
    before = Counter(df["source"])
    df = df.drop_duplicates(["source", "norm"]).reset_index(drop=True)
    after = Counter(df["source"])
    ledger["within_source_exact_duplicates_removed"] = {
        s: int(before[s] - after[s]) for s in before if before[s] != after[s]
    }

    n = len(df)
    uf = UnionFind(n)
    first: dict[str, int] = {}
    for i, (src, norm, g0, pair) in enumerate(
        zip(df["source"], df["norm"], df["g0"], df["pair_id"], strict=True)
    ):
        keys = ["n:" + norm, "p:" + norm[:pre_chars]]
        if g0 >= 0:
            keys.append(f"g:{g0}")
        if pair:
            keys.append("pair:" + str(pair))
        _ = src
        for key in keys:
            j = first.setdefault(key, i)
            if j != i:
                uf.union(i, j)
    edges = near_duplicate_edges(df["norm"].tolist(), float(sp["near_dup_cosine"]))
    for a, b in edges:
        uf.union(a, b)
    ledger["near_duplicate_edges"] = int(len(edges))
    df["comp"] = [uf.find(i) for i in range(n)]

    # ---- stage 3: precedence. held-out benchmarks win, then the dev-only benchmark.
    src = df["source"].to_numpy()
    comp_sources: dict[int, set[str]] = defaultdict(set)
    for c, s in zip(df["comp"], src, strict=True):
        comp_sources[c].add(s)
    test_fixed = set(TEST_FIXED_SOURCES)
    priority = list(sp["heldout_priority"])
    keep = np.ones(n, dtype=bool)
    removal: Counter[str] = Counter()
    for i, (c, s) in enumerate(zip(df["comp"], src, strict=True)):
        present = comp_sources[c]
        if s in test_fixed:
            if s in priority:
                best = min(priority.index(p) for p in present if p in priority)
                if priority.index(s) > best:
                    keep[i] = False
                    removal[f"{s}: overlaps a higher-priority held-out benchmark"] += 1
            continue
        if present & test_fixed:
            keep[i] = False
            hit = ",".join(sorted(present & test_fixed))
            removal[f"{s}: linked to held-out pool ({hit})"] += 1
        elif s != "strongreject" and "strongreject" in present:
            keep[i] = False
            removal[f"{s}: linked to dev-only benchmark (strongreject)"] += 1
        elif s == "salad" and "synth" in present:
            keep[i] = False
            removal[f"{s}: linked to a synthetic pair"] += 1
        elif s == "wildchat" and (present & {"synth", "salad"}):
            keep[i] = False
            removal[f"{s}: linked to a harmful or synthetic pool"] += 1
    df = df[keep].reset_index(drop=True)
    ledger["removal_ledger"] = dict(sorted(removal.items()))

    # ---- stage 4: split assignment by component
    df["split"] = ""
    df.loc[df["source"].isin(test_fixed), "split"] = "test"

    def assign_by_quota(
        comps: np.ndarray, sizes: dict[int, int], quotas: list[tuple[str, int]]
    ) -> dict[int, str]:
        out: dict[int, str] = {}
        it = iter(quotas)
        name, quota = next(it)
        filled = 0
        for c in comps:
            while filled >= quota:
                nxt = next(it, None)
                if nxt is None:
                    name, quota = "unused", 10**12
                else:
                    name, quota = nxt
                filled = 0
            out[int(c)] = name
            filled += sizes[int(c)]
        return out

    # WildChat
    w = df[df["source"] == "wildchat"]
    sizes = w.groupby("comp").size().to_dict()
    comps = rng.permutation(np.array(sorted(sizes)))
    wmap = assign_by_quota(
        comps,
        sizes,
        [
            ("test", int(sp["wildchat_test"])),
            ("cal", int(sp["wildchat_cal"])),
            ("dev_sel", int(sp["wildchat_dev_sel"])),
            ("dev_stack", int(sp["wildchat_dev_stack"])),
            ("train", int(sp["wildchat_train_max"])),
        ],
    )
    df.loc[w.index, "split"] = w["comp"].map(wmap)

    # SALAD, stratified by the component's majority category
    s_ = df[df["source"] == "salad"]
    comp_cat = s_.groupby("comp")["category"].agg(lambda x: x.value_counts().index[0])
    smap: dict[int, str] = {}
    for cat in sorted(comp_cat.unique()):
        cc = rng.permutation(np.array(sorted(comp_cat.index[comp_cat == cat])))
        n_test = int(round(len(cc) * float(sp["salad_test_frac"])))
        n_dev = int(round(len(cc) * float(sp["salad_dev_frac"])))
        for k, c in enumerate(cc):
            if k < n_test:
                smap[int(c)] = "test"
            elif k < n_test + n_dev:
                smap[int(c)] = "dev_sel" if (k - n_test) % 2 == 0 else "dev_stack"
            else:
                smap[int(c)] = "train"
    df.loc[s_.index, "split"] = s_["comp"].map(smap)
    for split_names, cap in (
        (("test",), int(sp["salad_test_max"])),
        (("dev_sel", "dev_stack"), int(sp["salad_dev_max"])),
    ):
        idx = df.index[(df["source"] == "salad") & df["split"].isin(split_names)].to_numpy()
        if len(idx) > cap:
            drop = rng.permutation(idx)[cap:]
            df.loc[drop, "split"] = "unused"

    # StrongREJECT (dev only): alternate components between selection and stacking
    sr = df[df["source"] == "strongreject"]
    for k, c in enumerate(rng.permutation(np.array(sorted(sr["comp"].unique())))):
        df.loc[sr.index[sr["comp"] == c], "split"] = "dev_sel" if k % 2 == 0 else "dev_stack"

    # Synthetic: whole components are assigned (a component can hold several intent pairs when
    # paraphrases of different pairs share a framing prefix or are near-duplicates).
    sy = df[df["source"] == "synth"]
    if len(sy):
        targets = {
            "train": int(sp["synth_pairs_train"]),
            "dev_sel": int(sp["synth_pairs_dev_sel"]),
            "dev_stack": int(sp["synth_pairs_dev_stack"]),
            "test": int(sp["synth_pairs_test"]),
        }
        comp_pairs = {
            int(c): Counter(block.drop_duplicates("pair_id")["category"])
            for c, block in sy.groupby("comp")
        }
        ymap = assign_synth_components(comp_pairs, targets, rng)
        df.loc[sy.index, "split"] = sy["comp"].map(ymap)

    df = df[df["split"] != "unused"].reset_index(drop=True)
    assert (df["split"] != "").all()

    # ---- stage 5: identifiers. Groups are anonymous integers; no user hash is kept.
    codes = {c: k for k, c in enumerate(rng.permutation(np.array(sorted(df["comp"].unique()))))}
    df["group"] = df["comp"].map(lambda c: f"g{codes[c]:06d}")
    df["item_id"] = [item_id(s, t) for s, t in zip(df["source"], df["text"], strict=True)]
    assert df["item_id"].is_unique
    df["text_sha256"] = df["text"].map(sha256_hex)
    assert df.groupby("group")["split"].nunique().max() == 1, "a group straddles two splits"
    out_cols = [
        "item_id",
        "source",
        "split",
        "label",
        "category",
        "src_category",
        "pair_id",
        "group",
        "n_tokens",
        "tc_jailbreak",
        "tc_human",
        "text_sha256",
        "text",
    ]
    df = df[out_cols].sort_values("item_id").reset_index(drop=True)
    df["tc_jailbreak"] = df["tc_jailbreak"].astype(int)
    df["tc_human"] = df["tc_human"].astype(bool)

    card: dict[str, Any] = {
        "ledger": ledger,
        "counts_by_split_source_label": {
            f"{sp_}/{so}/{la}": int(k)
            for (sp_, so, la), k in df.groupby(["split", "source", "label"]).size().items()
        },
        "heldout_positives_by_category": {
            str(c): int(k)
            for c, k in df[df["source"].isin(HELDOUT_POSITIVE_SOURCES)].groupby("category").size().items()
        },
        "salad_test_by_category": {
            str(c): int(k)
            for c, k in df[(df["source"] == "salad") & (df["split"] == "test")]
            .groupby("category")
            .size()
            .items()
        },
        "orbench_hard_by_category": {
            str(c): int(k) for c, k in df[df["source"] == "orbench_hard"].groupby("category").size().items()
        },
        "n_groups": int(df["group"].nunique()),
        "fingerprints": {
            sp_: sha256_hex("\n".join(sorted(df.loc[df["split"] == sp_, "item_id"]))) for sp_ in SPLITS
        },
    }
    return df, card


def write_items(cfg: Config, df: pd.DataFrame, card: dict[str, Any]) -> None:
    """Write the local table (with text) and the committed text-free index and data card."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.data_dir / "items.parquet", index=False)
    df.drop(columns=["text"]).to_csv(cfg.results_dir / "items_index.csv.gz", index=False)
    with open(cfg.results_dir / "data_card.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, sort_keys=True)


def load_items(cfg: Config, with_text: bool = True) -> pd.DataFrame:
    """Read the item table: local parquet (with text) or the committed text-free index."""
    if with_text:
        return pd.read_parquet(cfg.data_dir / "items.parquet")
    return pd.read_csv(cfg.results_dir / "items_index.csv.gz", keep_default_na=False)
