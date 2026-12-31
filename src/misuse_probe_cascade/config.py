"""Configuration loading. One YAML file drives every step."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class Config:
    """Thin typed wrapper around the YAML configuration."""

    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def _path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def data_dir(self) -> Path:
        return self._path("data_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self._path("artifacts_dir")

    @property
    def results_dir(self) -> Path:
        return self._path("results_dir")

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def policy_path(self) -> Path:
        return self.root / "policy" / "policy.yaml"

    @property
    def category_map_path(self) -> Path:
        return self.root / "policy" / "category_map.yaml"

    @property
    def sources_path(self) -> Path:
        return self.root / "configs" / "sources.yaml"


def load_config(path: Path | str | None = None, root: Path | None = None) -> Config:
    """Load the configuration file (default: ``configs/default.yaml``)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, root=root if root is not None else REPO_ROOT)


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict)
    return data
