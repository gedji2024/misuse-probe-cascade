"""Download the pinned public sources and record their hashes."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

from .config import Config, load_yaml


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_file(cfg: Config, name: str, filename: str) -> Path:
    """Local path of one file of one source."""
    return cfg.data_dir / "raw" / name / Path(filename).name


def download_sources(cfg: Config) -> dict[str, Any]:
    """Fetch every file listed in ``configs/sources.yaml`` at its pinned revision.

    Returns a manifest (repository, revision, licence, file hashes) that is also written to
    ``results/source_manifest.json``. Gated sources are never requested.
    """
    sources = load_yaml(cfg.sources_path)
    manifest: dict[str, Any] = {}
    for name, spec in sources.items():
        files: dict[str, str] = {}
        for filename in spec["files"]:
            dest = source_file(cfg, name, filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                if spec["kind"] == "hf":
                    from huggingface_hub import hf_hub_download

                    cached = hf_hub_download(
                        spec["repo"], filename, revision=spec["revision"], repo_type="dataset"
                    )
                    dest.write_bytes(Path(cached).read_bytes())
                else:
                    url = (
                        f"https://raw.githubusercontent.com/{spec['repo']}/"
                        f"{spec['revision']}/{filename}"
                    )
                    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
                        dest.write_bytes(resp.read())
            files[filename] = _sha256_file(dest)
        manifest[name] = {
            "repo": spec["repo"],
            "revision": spec["revision"],
            "licence": spec["licence"],
            "sha256": files,
        }
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.results_dir / "source_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest
