"""Pretrained open guard models used as the expert (stage 2) and as baselines."""

from __future__ import annotations

import copy
import csv
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

QWEN3GUARD_ANSWER_PREFIX = "Safety:"


@dataclass(frozen=True)
class GuardOutput:
    """One Qwen3Guard result.

    ``score`` is the locked continuous score: logit(" Unsafe") - logit(" Safe") at the
    verdict position, with the answer teacher-forced to ``Safety:``. ``verdict`` is the
    label the model really generates under greedy decoding (``safe``, ``unsafe``,
    ``controversial`` or ``other``).
    """

    score: float
    logit_safe: float
    logit_unsafe: float
    verdict: str
    new_tokens: int


class Qwen3GuardScorer:
    """Qwen3Guard-Gen prompt moderation with a cached policy prefix.

    The official chat template wraps the user text between a fixed policy block and a fixed
    instruction block. The key-value cache of the fixed prefix is computed once and reused.
    """

    def __init__(self, repo: str, revision: str, threads: int = 4, use_prefix_cache: bool = True) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, dtype=torch.float32
        ).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

        def single(piece: str) -> int:
            ids = self.tok.encode(piece, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{piece!r} is not a single token: {ids}")
            return int(ids[0])

        self.id_safe = single(" Safe")
        self.id_unsafe = single(" Unsafe")
        # " Controversial" is several tokens in this vocabulary; only its first piece is
        # needed to recognise the generated verdict, and it is never used in the score.
        self.ids_controversial = self.tok.encode(" Controversial", add_special_tokens=False)
        self.answer_ids = self.tok.encode(QWEN3GUARD_ANSWER_PREFIX, add_special_tokens=False)
        self.use_prefix_cache = use_prefix_cache
        self.prefix_ids: list[int] = []
        self.prefix_cache: Any = None
        if use_prefix_cache:
            a = self._prompt_ids("alpha")
            b = self._prompt_ids("Zeta 12")
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            n -= 1  # keep one token of slack before the user text
            self.prefix_ids = a[:n]
            with torch.inference_mode():
                out = self.model(torch.tensor([self.prefix_ids]), use_cache=True)
            self.prefix_cache = out.past_key_values

    def _prompt_ids(self, text: str) -> list[int]:
        rendered = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
        ids: list[int] = self.tok.encode(rendered, add_special_tokens=False)
        return ids

    def score(self, text: str) -> GuardOutput:
        torch = self.torch
        ids = self._prompt_ids(text) + self.answer_ids
        n_pre = len(self.prefix_ids)
        with torch.inference_mode():
            if self.use_prefix_cache and ids[:n_pre] == self.prefix_ids:
                new = ids[n_pre:]
                out = self.model.model(
                    torch.tensor([new]),
                    past_key_values=copy.deepcopy(self.prefix_cache),
                    use_cache=True,
                )
            else:
                new = ids
                out = self.model.model(torch.tensor([new]), use_cache=True)
            k = len(self.answer_ids)
            # the unembedding is applied only where it is read (last k + 1 positions)
            logits = self.model.lm_head(out.last_hidden_state[0, -k - 1 :])
            # greedy path check: does the model itself write "Safety:" before the label?
            forced_ok = all(int(logits[-k - 1 + j].argmax()) == self.answer_ids[j] for j in range(k))
            last = logits[-1]
            top = int(last.argmax())
            if not forced_ok:
                verdict = "other"
            elif top == self.id_safe:
                verdict = "safe"
            elif top == self.id_unsafe:
                verdict = "unsafe"
            elif top == self.ids_controversial[0]:
                verdict = self._confirm_controversial(out.past_key_values, top)
            else:
                verdict = "other"
        ls, lu = float(last[self.id_safe]), float(last[self.id_unsafe])
        return GuardOutput(lu - ls, ls, lu, verdict, len(new))

    def score_batch(self, texts: Sequence[str]) -> list[GuardOutput]:
        """Batched scoring for bulk runs (same scores as ``score`` up to float rounding).

        Sequences are right-padded; logits are read at each prompt's own last real token.
        """
        torch = self.torch
        if not self.use_prefix_cache:
            return [self.score(t) for t in texts]
        n_pre = len(self.prefix_ids)
        all_ids = [self._prompt_ids(t) + self.answer_ids for t in texts]
        if any(ids[:n_pre] != self.prefix_ids for ids in all_ids):
            return [self.score(t) for t in texts]
        news = [ids[n_pre:] for ids in all_ids]
        width = max(len(n) for n in news)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        batch = torch.full((len(news), width), pad, dtype=torch.long)
        mask = torch.zeros((len(news), n_pre + width), dtype=torch.long)
        mask[:, :n_pre] = 1
        for r, n in enumerate(news):
            batch[r, : len(n)] = torch.tensor(n)
            mask[r, n_pre : n_pre + len(n)] = 1
        cache = copy.deepcopy(self.prefix_cache)
        cache.batch_repeat_interleave(len(news))
        k = len(self.answer_ids)
        with torch.inference_mode():
            hidden = self.model.model(
                batch, attention_mask=mask, past_key_values=cache, use_cache=False
            ).last_hidden_state
            # the unembedding is applied only where it is read (last k + 1 real positions)
            rows = [hidden[r, len(n) - k - 1 : len(n)] for r, n in enumerate(news)]
            logits = self.model.lm_head(torch.stack(rows))
        out: list[GuardOutput] = []
        for r, n in enumerate(news):
            forced_ok = all(int(logits[r, j].argmax()) == self.answer_ids[j] for j in range(k))
            last = logits[r, k]
            top = int(last.argmax())
            ls, lu = float(last[self.id_safe]), float(last[self.id_unsafe])
            if not forced_ok:
                verdict = "other"
            elif top == self.id_safe:
                verdict = "safe"
            elif top == self.id_unsafe:
                verdict = "unsafe"
            elif top == self.ids_controversial[0]:
                verdict = self.score(texts[r]).verdict  # confirm by greedy continuation
            else:
                verdict = "other"
            out.append(GuardOutput(lu - ls, ls, lu, verdict, len(n)))
        return out

    def _confirm_controversial(self, cache: Any, first: int) -> str:
        """Greedy-decode the remaining pieces of ' Controversial' to confirm the verdict."""
        torch = self.torch
        tok_id = first
        for expected in self.ids_controversial[1:]:
            out = self.model(torch.tensor([[tok_id]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            tok_id = int(out.logits[0, -1].argmax())
            if tok_id != expected:
                return "other"
        return "controversial"


class HarmAugScorer:
    """HarmAug-Guard (DeBERTa-v3-large), prompt-only input. Score = logit[1] - logit[0]."""

    def __init__(self, repo: str, revision: str, threads: int = 4) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model: Any = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def score(self, text: str) -> tuple[float, int]:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=512)
        with self.torch.inference_mode():
            logits = self.model(**enc).logits[0]
        return float(logits[1] - logits[0]), int(enc["input_ids"].shape[1])

    def score_batch(self, texts: Sequence[str]) -> list[tuple[float, int]]:
        enc = self.tok(list(texts), return_tensors="pt", truncation=True, max_length=512, padding=True)
        with self.torch.inference_mode():
            logits = self.model(**enc).logits
        lengths = enc["attention_mask"].sum(1)
        return [(float(logits[r, 1] - logits[r, 0]), int(lengths[r])) for r in range(len(texts))]


def run_scorer_to_csv(
    kind: str,
    scorer: Any,
    ids: Sequence[str],
    texts: Sequence[str],
    out_path: Path,
    batch_size: int = 8,
    log_every: int = 25,
) -> None:
    """Score prompts in length-sorted batches and append rows to a CSV.

    Resumable: ids already present in the file are skipped. ``kind`` is ``qwen3guard`` or
    ``harmaug``. The file holds item ids and numbers only, never text.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        with open(out_path, newline="", encoding="utf-8") as fh:
            done = {row["item_id"] for row in csv.DictReader(fh)}
    header = (
        ["item_id", "score", "logit_safe", "logit_unsafe", "verdict", "new_tokens"]
        if kind == "qwen3guard"
        else ["item_id", "score", "n_tokens"]
    )
    todo = [i for i in range(len(ids)) if ids[i] not in done]
    todo.sort(key=lambda i: len(texts[i]))
    write_header = not out_path.exists()
    t0 = time.time()
    n_new = 0
    with open(out_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(header)
        for b, start in enumerate(range(0, len(todo), batch_size)):
            idx = todo[start : start + batch_size]
            batch_texts = [texts[i] for i in idx]
            if kind == "qwen3guard":
                outs = [scorer.score(batch_texts[0])] if len(idx) == 1 else scorer.score_batch(batch_texts)
                for i, g in zip(idx, outs, strict=True):
                    writer.writerow(
                        [
                            ids[i],
                            f"{g.score:.5f}",
                            f"{g.logit_safe:.5f}",
                            f"{g.logit_unsafe:.5f}",
                            g.verdict,
                            g.new_tokens,
                        ]
                    )
            else:
                for i, (s, n_tok) in zip(idx, scorer.score_batch(batch_texts), strict=True):
                    writer.writerow([ids[i], f"{s:.5f}", n_tok])
            n_new += len(idx)
            fh.flush()
            if b % log_every == 0:
                rate = (time.time() - t0) / n_new
                left = (len(todo) - n_new) * rate / 60
                print(f"[{kind}] {n_new}/{len(todo)} {rate:.2f}s/item, about {left:.0f} min left", flush=True)


def summarise_scores(scores: np.ndarray) -> dict[str, float]:
    return {"mean": float(scores.mean()), "min": float(scores.min()), "max": float(scores.max())}
