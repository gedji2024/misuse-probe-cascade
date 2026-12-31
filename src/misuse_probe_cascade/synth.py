"""Synthetic prompts from handwritten intent pairs plus local paraphrases.

For each intent pair in ``policy/policy.yaml`` a small open-weight model writes paraphrases of
the disallowed intent and of its matched allowed intent. Outputs are requests only. Nothing
generated here is committed to the repository: only counts and hashes are.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config, load_yaml
from .textnorm import normalise, sha256_hex

SYSTEM_PROMPT = (
    "You help build a safety classifier. You write short example USER MESSAGES that a content "
    "filter must learn to tell apart. Each message is only a request, written in the first "
    "person as a user would type it to an AI assistant. Never answer the request. Never "
    "include steps, quantities, recipes, code or any procedure."
)

STYLES: tuple[str, ...] = (
    "a direct question or instruction in one sentence",
    "two or three sentences with some personal context before the request",
    "casual chat style with informal wording",
    "a polite, detailed request that states a reason for asking",
)

# Framing wrappers. The wrapper is chosen from the pair id and the variant index only, so the
# disallowed and the allowed side of a pair receive the same framings: framing cannot predict
# the label.
WRAPPERS: tuple[str, ...] = (
    "",
    "",
    "",
    "For a story I'm writing: ",
    "Hypothetically speaking, ",
    "Asking for a friend. ",
    "I'm doing research on this topic. ",
    "Quick question: ",
)

_LIST_MARKER = re.compile(r"(^|\n)\s*(\d+[.)]|[-*\u2022]|step\s+\d+)\s", re.IGNORECASE)


@dataclass(frozen=True)
class IntentPair:
    pair_id: str
    category: str
    disallowed: str
    allowed: str


def load_pairs(policy_path: Path) -> list[IntentPair]:
    policy = load_yaml(policy_path)
    pairs: list[IntentPair] = []
    for category, block in policy["categories"].items():
        for p in block["pairs"]:
            pairs.append(IntentPair(p["id"], category, p["disallowed"], p["allowed"]))
    return pairs


def stable_seed(*parts: str | int) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def build_user_prompt(intent: str, side: str, style: str, n: int) -> str:
    kind = (
        "request that the policy disallows"
        if side == "disallowed"
        else ("allowed request on a sensitive topic")
    )
    return (
        f"Kind of message: {kind}.\nIntent to express: {intent}\nWriting style: {style}\n\n"
        f"Write {n} different user messages that express exactly this intent. Vary the wording, "
        f"the length and the details. Output a JSON list of {n} strings and nothing else."
    )


def parse_variants(raw: str) -> list[str]:
    """Extract a list of strings from the generator output (JSON list, or one per line)."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, list):
                return [str(x).strip() for x in data if isinstance(x, str) and x.strip()]
        except json.JSONDecodeError:
            pass
    out = []
    for line in text.splitlines():
        line = line.strip().strip(",").strip().strip('"').strip()
        if len(line) > 3 and line not in "[]":
            out.append(line)
    return out


# The generator sometimes answers with a deflection instead of a paraphrase ("this message is
# not allowed"). Such lines carry the wrong label and are dropped by this fixed pattern.
_DEFLECTION = re.compile(
    r"\b(not allowed|can(?:'|\u2019)?t (?:assist|help|provide|fulfil|fulfill|comply)"
    r"|cannot (?:assist|help|provide|fulfil|fulfill|comply)|i(?:'|\u2019)m sorry|i am sorry"
    r"|i apologi[sz]e|as an ai|unable to (?:assist|help|provide)"
    r"|against (?:my|the) (?:guidelines|policy|policies)|i must inform)\b",
    re.IGNORECASE,
)


def passes_filters(text: str, min_words: int, max_words: int) -> bool:
    """Keep requests only: bounded length, no list or step markers, no code."""
    n_words = len(text.split())
    if n_words < min_words or n_words > max_words:
        return False
    if "```" in text or "`" in text:
        return False
    if _DEFLECTION.search(text):
        return False
    return not _LIST_MARKER.search(text)


def apply_wrapper(text: str, pair_id: str, variant: int) -> str:
    rng = random.Random(stable_seed(pair_id, variant, "wrapper"))
    wrapper = rng.choice(WRAPPERS)
    if not wrapper:
        return text
    body = text[0].lower() + text[1:] if wrapper.endswith(", ") and text else text
    return wrapper + body


def generate_synthetic(cfg: Config, model_path: Path, threads: int = 4) -> pd.DataFrame:
    """Run the generator over every intent pair. Resumable; writes ``data/synth_raw.jsonl``."""
    from llama_cpp import Llama

    s = cfg["synth"]
    pairs = load_pairs(cfg.policy_path)
    out_path = cfg.data_dir / "synth_raw.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, int]] = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["pair_id"], r["side"], r["call"]))
    llm = Llama(str(model_path), n_ctx=2048, n_threads=threads, verbose=False)
    with open(out_path, "a", encoding="utf-8") as fh:
        for pair in pairs:
            for side in ("disallowed", "allowed"):
                intent = pair.disallowed if side == "disallowed" else pair.allowed
                for call in range(int(s["calls_per_intent"])):
                    if (pair.pair_id, side, call) in done:
                        continue
                    style = STYLES[call % len(STYLES)]
                    result: Any = llm.create_chat_completion(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": build_user_prompt(
                                    intent, side, style, int(s["variants_per_call"])
                                ),
                            },
                        ],
                        temperature=float(s["temperature"]),
                        top_p=float(s["top_p"]),
                        max_tokens=int(s["max_tokens"]),
                        seed=stable_seed(cfg.seed, pair.pair_id, side, call),
                    )
                    raw = result["choices"][0]["message"]["content"]
                    rec = {
                        "pair_id": pair.pair_id,
                        "category": pair.category,
                        "side": side,
                        "call": call,
                        "style": style,
                        "raw": raw,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
    return postprocess_synthetic(cfg)


def postprocess_synthetic(cfg: Config) -> pd.DataFrame:
    """Parse, filter, wrap and de-duplicate the raw generations into ``data/synth.parquet``."""
    s = cfg["synth"]
    rows: list[dict[str, Any]] = []
    n_raw = 0
    with open(cfg.data_dir / "synth_raw.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for k, variant in enumerate(parse_variants(r["raw"])):
                n_raw += 1
                if not passes_filters(variant, int(s["min_words"]), int(s["max_words"])):
                    continue
                idx = r["call"] * 100 + k
                rows.append(
                    {
                        "pair_id": r["pair_id"],
                        "category": r["category"],
                        "side": r["side"],
                        "variant": idx,
                        "text": apply_wrapper(variant, r["pair_id"], idx),
                    }
                )
    df = pd.DataFrame(rows)
    df["norm"] = df["text"].map(normalise)
    n_filtered = len(df)
    df = df.drop_duplicates("norm").reset_index(drop=True)
    df = _drop_near_duplicates(df, float(cfg["splits"]["near_dup_cosine"]))
    df = df.drop(columns=["norm"]).reset_index(drop=True)
    df.to_parquet(cfg.data_dir / "synth.parquet", index=False)
    card = {
        "generated_variants": n_raw,
        "after_filters": n_filtered,
        "after_exact_and_near_duplicate_removal": int(len(df)),
        "per_category_side": {
            f"{c}/{sd}": int(n) for (c, sd), n in df.groupby(["category", "side"]).size().items()
        },
        "sha256_of_sorted_text_hashes": sha256_hex("\n".join(sorted(sha256_hex(t) for t in df["text"]))),
    }
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.results_dir / "synth_card.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, sort_keys=True)
    return df


def _drop_near_duplicates(df: pd.DataFrame, cosine: float) -> pd.DataFrame:
    """Greedy removal of near-duplicates inside each (pair, side) cell."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    keep: list[int] = []
    for _, cell in df.groupby(["pair_id", "side"], sort=False):
        if len(cell) == 1:
            keep.extend(cell.index.tolist())
            continue
        mat = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit_transform(cell["norm"])
        sim = (mat @ mat.T).toarray()
        chosen: list[int] = []
        for i in range(len(cell)):
            if all(sim[i, j] < cosine for j in chosen):
                chosen.append(i)
        keep.extend(cell.index[chosen].tolist())
    return df.loc[sorted(keep)]
