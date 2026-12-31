"""Hidden-activation features from the small open-weight model, and sentence embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# The Qwen2.5 chat template inserts a default system message when none is given. The probe
# input bypasses it on purpose: one user turn and the assistant header, written by hand.
PROBE_TEMPLATE = "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def format_probe_input(text: str) -> str:
    return PROBE_TEMPLATE.format(text=text)


class ActivationExtractor:
    """Runs the frozen backbone up to ``max_layer`` and pools the residual stream.

    ``hidden_states[L]`` is the residual stream after L transformer blocks. The model is cut
    after ``max_layer`` blocks, so the cost of a forward pass is proportional to ``max_layer``.
    Features of a layer do not depend on where the model is cut. The only exception is the
    last layer of the full model, which is the library's final hidden state (after the final
    normalisation).
    """

    def __init__(self, repo: str, revision: str, max_layer: int, threads: int = 4) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float32)
        self.n_layers_total = int(model.config.num_hidden_layers)
        if not 1 <= max_layer <= self.n_layers_total:
            raise ValueError(f"max_layer must be in 1..{self.n_layers_total}")
        self.backbone: Any = model.model
        self.backbone.layers = self.backbone.layers[:max_layer]
        if max_layer < self.n_layers_total:
            # The library applies the final normalisation to the last entry of
            # ``hidden_states``. In a truncated model that entry is ``max_layer``, which must
            # stay the raw residual stream, exactly as the full model returns it for that layer.
            self.backbone.norm = torch.nn.Identity()
        self.backbone.eval()
        self.max_layer = max_layer
        self.hidden_size = int(model.config.hidden_size)
        self.n_params_used = sum(p.numel() for p in self.backbone.layers.parameters())

    def encode(self, texts: Sequence[str], layers: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean-pooled, last-token) features, each of shape [n, len(layers), d]."""
        torch = self.torch
        enc = self.tokenizer([format_probe_input(t) for t in texts], return_tensors="pt", padding=True)
        with torch.inference_mode():
            out = self.backbone(**enc, output_hidden_states=True)
        mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
        last_idx = enc["attention_mask"].sum(1) - 1
        rows = torch.arange(len(texts))
        means, lasts = [], []
        for layer in layers:
            h = out.hidden_states[layer]
            means.append((h * mask).sum(1) / mask.sum(1))
            lasts.append(h[rows, last_idx])
        return (
            torch.stack(means, 1).numpy().astype(np.float32),
            torch.stack(lasts, 1).numpy().astype(np.float32),
        )


def extract_to_disk(
    extractor: ActivationExtractor,
    ids: Sequence[str],
    texts: Sequence[str],
    layers: Sequence[int],
    out_path: Path,
    batch_size: int = 16,
    log_every: int = 50,
) -> None:
    """Extract features for many prompts, sorted by length, and save one ``.npz`` file."""
    import time

    order = np.argsort([len(t) for t in texts])
    mean = np.zeros((len(texts), len(layers), extractor.hidden_size), dtype=np.float16)
    last = np.zeros_like(mean)
    t0 = time.time()
    for b, start in enumerate(range(0, len(order), batch_size)):
        idx = order[start : start + batch_size]
        m, la = extractor.encode([texts[int(i)] for i in idx], layers)
        mean[idx] = m.astype(np.float16)
        last[idx] = la.astype(np.float16)
        if b % log_every == 0:
            done = start + len(idx)
            print(f"[features] {done}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ids=np.array(ids), layers=np.array(layers), mean=mean, last=last)


class Embedder:
    """Sentence embeddings (CLS pooling, L2-normalised) for the embedding baseline."""

    def __init__(self, repo: str, revision: str, threads: int = 4) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_pretrained(repo, revision=revision).eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.inference_mode():
            cls = self.model(**enc).last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls, dim=-1)
        return cls.numpy().astype(np.float32)


def embed_to_disk(
    embedder: Embedder, ids: Sequence[str], texts: Sequence[str], out_path: Path, batch_size: int = 32
) -> None:
    order = np.argsort([len(t) for t in texts])
    out: np.ndarray | None = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        e = embedder.encode([texts[int(i)] for i in idx])
        if out is None:
            out = np.zeros((len(texts), e.shape[1]), dtype=np.float32)
        out[idx] = e
    assert out is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ids=np.array(ids), emb=out)
