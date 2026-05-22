"""Foundation model embedding extractor base.

Each FM wrapper exposes:
  - ``name``: unique string identifier
  - ``encode(images)``: (B, 3, H, W) tensor -> (B, D) embedding tensor
  - ``preprocess(image)``: PIL.Image -> (3, H, W) tensor (the model's required transforms)
  - ``checkpoint_hash()``: a stable hash of the loaded weights (for reproducibility manifest)

The audit pipeline calls these via ``EmbeddingExtractor`` which handles batching,
device placement, and caching to disk via shortcut_med.utils.io.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ..data.base import Sample
from ..utils.io import CacheEntry, hash_str, load_embeddings, make_key, save_embeddings


class FMWrapper(ABC):
    name: str = "base"
    embed_dim: int = 0

    @abstractmethod
    def preprocess(self, image: Image.Image) -> torch.Tensor: ...

    @abstractmethod
    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor: ...

    def checkpoint_hash(self) -> str:
        """Return a hash of the model parameters for reproducibility manifest."""
        try:
            buf = b""
            for p in self._params_for_hash():
                buf += p.detach().cpu().contiguous().numpy().tobytes()[:1024]
            return hashlib.sha256(buf).hexdigest()[:16]
        except Exception:
            return "unhashable"

    def _params_for_hash(self) -> Iterable[torch.Tensor]:
        # Default: all model params; override in subclasses for efficiency
        if hasattr(self, "model"):
            return list(self.model.parameters())[:5]
        return []


class _PILSampleDataset(Dataset):
    """Wraps a list of Sample objects + a preprocess fn into a torch Dataset.

    Used internally by EmbeddingExtractor. We don't need labels here — only images.
    """
    def __init__(self, samples: list[Sample], preprocess):
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s.image_path).convert("RGB")
        return self.preprocess(img), idx  # we return idx to map back to sample order


class EmbeddingExtractor:
    """Run an FM over a dataset and cache embeddings."""

    def __init__(self, fm: FMWrapper, cache_dir: str | Path = "cache",
                 device: str | None = None, batch_size: int = 32, num_workers: int = 2):
        self.fm = fm
        self.cache_dir = Path(cache_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.num_workers = num_workers
        if hasattr(self.fm, "model"):
            self.fm.model = self.fm.model.to(self.device).eval()

    def transform_hash(self) -> str:
        """A stable hash of the FM's preprocess pipeline (used for cache invalidation).
        We sample the same fixed image, run preprocess, and hash a few statistics.
        """
        rng_img = Image.new("RGB", (224, 224), color=(123, 117, 104))
        t = self.fm.preprocess(rng_img)
        sig = f"{tuple(t.shape)}|{float(t.mean()):.5f}|{float(t.std()):.5f}|{self.fm.name}"
        return hash_str(sig)

    def extract(self, samples: list[Sample], dataset_name: str, split: str = "all",
                force: bool = False) -> tuple[torch.Tensor, list[str]]:
        """Extract or load embeddings for the given samples. Returns (embeddings, sample_ids)."""
        thash = self.transform_hash()
        key = make_key(self.fm.name, dataset_name, split, thash)
        try:
            if not force:
                emb, _meta, sample_ids = load_embeddings(self.cache_dir, key)
                return emb, list(sample_ids)
        except FileNotFoundError:
            pass

        ds = _PILSampleDataset(samples, self.fm.preprocess)
        loader = DataLoader(ds, batch_size=self.batch_size, num_workers=self.num_workers,
                            shuffle=False, pin_memory=(self.device == "cuda"))

        import gc, tempfile
        SHARD_BATCHES = 500
        shard_dir = Path(tempfile.mkdtemp(prefix="extract_shards_"))
        shard_paths = []
        shard_emb, shard_idx = [], []
        n_shards = 0
        for batch_i, (batch, idx) in enumerate(tqdm(loader, desc=f"{self.fm.name}/{dataset_name}/{split}")):
            batch = batch.to(self.device, non_blocking=True)
            with torch.no_grad():
                e = self.fm.encode(batch).detach().cpu()
            shard_emb.append(e)
            shard_idx.append(idx)
            del batch, e
            if (batch_i + 1) % SHARD_BATCHES == 0:
                shard_e = torch.cat(shard_emb, dim=0).float()
                shard_i = torch.cat(shard_idx, dim=0)
                shard_path = shard_dir / f"shard_{n_shards:04d}.pt"
                torch.save({"emb": shard_e, "idx": shard_i}, shard_path)
                shard_paths.append(shard_path)
                shard_emb, shard_idx = [], []
                del shard_e, shard_i
                gc.collect()
                n_shards += 1
        if shard_emb:
            shard_e = torch.cat(shard_emb, dim=0).float()
            shard_i = torch.cat(shard_idx, dim=0)
            shard_path = shard_dir / f"shard_{n_shards:04d}.pt"
            torch.save({"emb": shard_e, "idx": shard_i}, shard_path)
            shard_paths.append(shard_path)
            shard_emb, shard_idx = [], []
            del shard_e, shard_i
            gc.collect()
        # Load all shards back and concatenate
        all_emb_loaded, all_idx_loaded = [], []
        for sp in shard_paths:
            d = torch.load(sp, weights_only=True)
            all_emb_loaded.append(d["emb"])
            all_idx_loaded.append(d["idx"])
            sp.unlink()
        shard_dir.rmdir()
        emb = torch.cat(all_emb_loaded, dim=0).float()
        idx = torch.cat(all_idx_loaded, dim=0).numpy()
        del all_emb_loaded, all_idx_loaded
        gc.collect()
        # Re-order to match sample order (DataLoader shuffles=False so this is a no-op,
        # but be safe)
        order = np.argsort(idx)
        emb = emb[order]
        sample_ids = [samples[i].sample_id for i in range(len(samples))]

        entry = CacheEntry(
            key=key, model_name=self.fm.name, dataset=dataset_name, split=split,
            n=int(emb.shape[0]), d=int(emb.shape[1]), transform_hash=thash,
            model_checkpoint_hash=self.fm.checkpoint_hash(),
        )
        save_embeddings(self.cache_dir, emb, entry, sample_ids=np.asarray(sample_ids))
        return emb, sample_ids
