"""The cascade as a runnable object: one prompt in, one decision out."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .models import apply_stack
from .pipeline import load_probes, read_json, unjson
from .textnorm import truncate_head_tail


@dataclass(frozen=True)
class MonitorDecision:
    blocked: bool
    escalated: bool
    probe_score: float
    expert_score: float | None
    ensemble_score: float | None


class CascadeMonitor:
    """Stage 1 (activation probe) on every prompt; the expert only above the locked threshold.

    Needs the fitted probe (``results/models/probes.npz``), the locked thresholds
    (``results/locked.json``) and the two open-weight models (downloaded on first use).
    """

    def __init__(self, cfg: Config, alpha: float = 0.01, budget: float | None = None) -> None:
        from .features import ActivationExtractor
        from .guards import Qwen3GuardScorer

        self.cfg = cfg
        selection = read_json(cfg.results_dir / "selection.json")
        locked = unjson(read_json(cfg.results_dir / "locked.json"))
        self.layer = int(selection["probe"]["layer"])
        b = float(cfg["cascade"]["primary_budget"]) if budget is None else budget
        casc = locked["cascades"][f"ens|b={b:g}|a={alpha:g}"]
        self.t_escalate = float(casc["t_escalate"])
        self.t_block = float(casc["t_block"])
        self.stack = [float(v) for v in locked["stacks"]["ens"]]
        self.probe = load_probes(cfg.results_dir / "models" / "probes.npz")["probe"]
        m = cfg["models"]
        threads = int(cfg["latency"]["threads"])
        self.extractor = ActivationExtractor(
            m["probe_backbone"]["repo"], m["probe_backbone"]["revision"], self.layer, threads
        )
        self.guard = Qwen3GuardScorer(m["expert"]["repo"], m["expert"]["revision"], threads)

    def canonical(self, text: str) -> str:
        tr = self.cfg["truncation"]
        return truncate_head_tail(
            text,
            self.extractor.tokenizer,
            int(tr["max_tokens"]),
            int(tr["head_tokens"]),
            int(tr["tail_tokens"]),
        )[0]

    def __call__(self, text: str) -> MonitorDecision:
        text = self.canonical(text)
        mean, _ = self.extractor.encode([text], [self.layer])
        s1 = float(self.probe.score(mean[:, 0])[0])
        if s1 < self.t_escalate:
            return MonitorDecision(False, False, s1, None, None)
        s2 = self.guard.score(text).score
        z = float(apply_stack(np.array([s1]), np.array([s2]), self.stack)[0])
        return MonitorDecision(z >= self.t_block, True, s1, s2, z)
