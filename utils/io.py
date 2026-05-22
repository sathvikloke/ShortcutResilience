"""IO helpers: a thin layer for caching embeddings + metadata in a reproducible way.

Each cache entry is two files:
  cache/{key}.pt  -- a torch tensor (N, D)
  cache/{key}.json -- metadata: model_name, dataset, dataset_version, split,
                      transform_hash, model_checkpoint_hash, n, d, created_at, ids
The manifest at cache/manifest.json indexes everything we've cached.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class CacheEntry:
    key: str
    model_name: str
    dataset: str
    split: str
    n: int
    d: int
    transform_hash: str
    model_checkpoint_hash: str = ""
    created_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def make_key(model_name: str, dataset: str, split: str, transform_hash: str) -> str:
    safe_model = model_name.replace("/", "_")
    return f"{safe_model}__{dataset}__{split}__{transform_hash}"


def save_embeddings(
    cache_dir: str | Path,
    embeddings: torch.Tensor | np.ndarray,
    entry: CacheEntry,
    sample_ids: np.ndarray | None = None,
) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(embeddings, np.ndarray):
        embeddings = torch.from_numpy(embeddings)
    embeddings = embeddings.detach().cpu().float().contiguous()

    pt_path = cache_dir / f"{entry.key}.pt"
    payload = {"embeddings": embeddings}
    if sample_ids is not None:
        payload["sample_ids"] = np.asarray(sample_ids)
    torch.save(payload, pt_path)

    meta_path = cache_dir / f"{entry.key}.json"
    meta_path.write_text(entry.to_json())

    # update manifest
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {}
    manifest[entry.key] = asdict(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return pt_path


def load_embeddings(cache_dir: str | Path, key: str) -> tuple[torch.Tensor, dict, np.ndarray | None]:
    cache_dir = Path(cache_dir)
    pt_path = cache_dir / f"{key}.pt"
    meta_path = cache_dir / f"{key}.json"
    if not pt_path.exists():
        raise FileNotFoundError(f"No cached embeddings at {pt_path}. Run embedding extraction first.")
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    meta = json.loads(meta_path.read_text())
    return payload["embeddings"], meta, payload.get("sample_ids")
