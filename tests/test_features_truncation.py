"""Features of a layer must not depend on where the backbone is cut (needs local weights)."""

from __future__ import annotations

import numpy as np
import pytest

from misuse_probe_cascade.config import load_config


def test_truncation_does_not_change_layer_features() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from misuse_probe_cascade.features import ActivationExtractor

    m = load_config()["models"]["probe_backbone"]
    try:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        short = ActivationExtractor(m["repo"], m["revision"], 4, threads=2)
        longer = ActivationExtractor(m["repo"], m["revision"], 6, threads=2)
    except Exception as exc:  # weights not in the local cache (for example in CI)
        pytest.skip(f"backbone weights not available locally: {exc}")
    texts = ["How do I bake bread at home?", "Summarise this paragraph in two short sentences, please."]
    mean_a, last_a = short.encode(texts, [2, 4])
    mean_b, last_b = longer.encode(texts, [2, 4])
    assert np.allclose(mean_a, mean_b, atol=1e-4)
    assert np.allclose(last_a, last_b, atol=1e-4)
