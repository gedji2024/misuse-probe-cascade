"""Trained first-stage classifiers: activation probe, TF-IDF and embedding baselines."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def logreg(c: float, max_iter: int = 2000, balanced: bool = True) -> Any:
    """L2 logistic regression (lbfgs). Wrapped so that one place sets the solver options."""
    import warnings

    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(
            C=c, class_weight="balanced" if balanced else None, max_iter=max_iter
        )


def _fit(model: Any, x: Any, y: np.ndarray) -> Any:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return model.fit(x, y)


@dataclass(frozen=True)
class LinearProbe:
    """Standardisation followed by a linear score (a logit)."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def score(self, x: np.ndarray) -> np.ndarray:
        out: np.ndarray = ((x - self.mean) / self.scale) @ self.coef + self.intercept
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> LinearProbe:
        return LinearProbe(
            np.asarray(d["mean"], dtype=np.float32),
            np.asarray(d["scale"], dtype=np.float32),
            np.asarray(d["coef"], dtype=np.float32),
            float(d["intercept"]),
        )


def fit_linear_probe(x: np.ndarray, y: np.ndarray, c: float, max_iter: int = 2000) -> LinearProbe:
    """L2 logistic regression with balanced class weights on standardised features."""
    mean = x.mean(0)
    scale = x.std(0) + 1e-6
    lr = _fit(logreg(c, max_iter), (x - mean) / scale, y)
    return LinearProbe(
        mean.astype(np.float32),
        scale.astype(np.float32),
        lr.coef_[0].astype(np.float32),
        float(lr.intercept_[0]),
    )


def fit_tfidf(texts: Sequence[str], y: np.ndarray, c: float) -> Any:
    """Word 1-2 gram and character 3-5 gram TF-IDF, then logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline

    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
            ),
        ]
    )
    pipe = Pipeline(
        [
            ("feats", feats),
            ("lr", logreg(c)),
        ]
    )
    return _fit(pipe, list(texts), y)


def fit_stack(s1: np.ndarray, s2: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Ensemble z = a0 + a1*s1 + a2*s2, logistic regression with balanced class weights."""
    lr = _fit(logreg(1.0), np.column_stack([s1, s2]), y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0]), float(lr.coef_[0, 1])


def apply_stack(s1: np.ndarray, s2: np.ndarray, coefs: Sequence[float]) -> np.ndarray:
    out: np.ndarray = coefs[0] + coefs[1] * s1 + coefs[2] * s2
    return out


def selection_criterion(
    benign: np.ndarray, positives_by_source: Mapping[str, np.ndarray], alpha: float = 0.01
) -> float:
    """Model-selection score: mean over dev harmful sources of recall at the threshold that
    flags floor(alpha * n) dev benign prompts."""
    k = math.floor(alpha * len(benign))
    t = np.sort(benign)[::-1][k - 1] if k > 0 else float("inf")
    recalls = [float(np.mean(p >= t)) for p in positives_by_source.values() if len(p)]
    return float(np.mean(recalls)) if recalls else float("nan")


class FeatureStore:
    """Read-only access to activation features saved by ``features.extract_to_disk``.

    Files may hold different layer sets; a layer must exist in the file of each requested id.
    """

    def __init__(self, paths: Sequence[Path]) -> None:
        self._mean: list[np.ndarray] = []
        self._last: list[np.ndarray] = []
        self._layers: list[list[int]] = []
        self._where: dict[str, tuple[int, int]] = {}
        for k, path in enumerate(paths):
            z = np.load(path)
            self._layers.append([int(v) for v in z["layers"]])
            self._mean.append(z["mean"])
            self._last.append(z["last"])
            for row, item in enumerate(z["ids"]):
                self._where.setdefault(str(item), (k, row))

    def has(self, item: str) -> bool:
        return item in self._where

    def get(self, ids: Sequence[str], layer: int, kind: str) -> np.ndarray:
        """Features for ``ids`` at ``layer``. kind: mean, last or concat."""
        stores = {"mean": [self._mean], "last": [self._last], "concat": [self._mean, self._last]}[kind]
        where = np.array([self._where[i] for i in ids], dtype=np.int64).reshape(-1, 2)
        blocks = []
        for store in stores:
            block = np.zeros((len(ids), store[0].shape[2]), dtype=np.float32)
            for k in np.unique(where[:, 0]):
                sel = where[:, 0] == k
                li = self._layers[int(k)].index(layer)
                block[sel] = store[int(k)][where[sel, 1], li]
            blocks.append(block)
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)


def fit_embedding_lr(x: np.ndarray, y: np.ndarray, c: float) -> Any:
    """Logistic regression on sentence embeddings (the embedding baseline)."""
    return _fit(logreg(c), x, y)
