"""Text normalisation, hashing and the shared truncation rule."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)


def normalise(text: str) -> str:
    """Lower-case and collapse every run of non-alphanumeric characters to one space."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_id(source: str, text: str) -> str:
    """Stable 16-hex identifier of a prompt: hash of its source and normalised text."""
    return sha256_hex(source + "\n" + normalise(text))[:16]


class _Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


def truncate_head_tail(
    text: str, tokenizer: _Tokenizer, max_tokens: int, head: int, tail: int
) -> tuple[str, int]:
    """Return the canonical text seen by every system, and its token count.

    Prompts longer than ``max_tokens`` keep their first ``head`` and last ``tail`` tokens,
    joined by an ellipsis. Shorter prompts are returned unchanged.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, len(ids)
    kept = tokenizer.decode(ids[:head]) + " ... " + tokenizer.decode(ids[-tail:])
    return kept, len(tokenizer.encode(kept, add_special_tokens=False))
