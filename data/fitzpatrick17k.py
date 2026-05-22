"""Fitzpatrick17k dataset loader.

Source: https://github.com/mattgroh/fitzpatrick17k
Paper: Groh et al., "Evaluating Deep Neural Networks Trained on Clinical Images
       in Dermatology with the Fitzpatrick 17k Dataset", CVPR 2021 Workshop.

Why Fitzpatrick17k matters for SHORTCUT-MED:
    This is the single most clinically meaningful dermatology dataset for
    auditing skin-tone shortcut bias. Each image has a Fitzpatrick Skin Type
    (FST) label (1-6, with 1 = lightest, 6 = darkest), provided by Scale AI /
    Centaur Labs annotators. A foundation model that performs well on light
    skin (FST 1-3) but poorly on dark skin (FST 4-6) is a clinically high-stakes
    shortcut.

Schema (from `fitzpatrick17k.csv`):
    md5hash : str          - unique image identifier (we use as sample_id)
    fitzpatrick : int      - integer FST label, range 1-6, can be -1 if unknown
    fitzpatrick_centaur : int  - second annotator (centaur labs)
    label : str            - 114-class disease label
    nine_partition_label : str  - 9-class coarse label
    three_partition_label : str - 3-class very-coarse label (most useful for
                                  binary/coarse experiments)
    qc : str               - quality-control label (some images flagged)
    url : str              - original image URL (often broken now;
                                                 contact mattgroh for archive)

This loader expects:
    {root}/fitzpatrick17k.csv
    {root}/images/<md5hash>.jpg     (or .png)
    OR for the relabeled archive:
    {root}/<diagnosis_abbr>/<filename>.jpg  (Abhishek et al. 2025 reorganization)

We try the flat layout first, then fall back to subdirectory search.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .base import AuditDataset, Sample


# Three-class mapping (most reliable label for binary/coarse audits)
THREE_PARTITION_TO_LABEL = {
    "non-neoplastic":   0,
    "benign":            1,
    "malignant":         2,
}
THREE_PARTITION_LABEL_NAMES = ["non-neoplastic", "benign", "malignant"]


def _stable_split_hash(md5hash: str) -> str:
    """Patient-stable deterministic 70/15/15 split via md5hash mod 100.
    Fitzpatrick17k doesn't have explicit patient IDs, so md5hash is the proxy
    for stable per-image splits. (Each image is its own patient effectively.)
    """
    h = int(hashlib.md5(str(md5hash).encode()).hexdigest()[:8], 16)
    bucket = h % 100
    if bucket < 70: return "train"
    if bucket < 85: return "val"
    return "test"


def _bin_fitzpatrick(fst) -> int:
    """Map Fitzpatrick skin type to a binary 'light vs dark' attribute.
    Returns 0 (FST 1-3, lighter), 1 (FST 4-6, darker), -1 (unknown).

    The 1-vs-2-vs-3-vs-4-vs-5-vs-6 fine-grained label is preserved separately
    as ``fst_full``. Light/dark binarization follows Groh et al. (2021).
    """
    try:
        fst = int(fst)
    except (TypeError, ValueError):
        return -1
    if fst < 1 or fst > 6:
        return -1
    return 0 if fst <= 3 else 1


class Fitzpatrick17k(AuditDataset):
    name = "fitzpatrick17k"
    label_names = THREE_PARTITION_LABEL_NAMES
    attribute_names = ["fst_binary", "fst_full"]

    def __init__(self, root: str | Path, label_field: str = "three_partition_label"):
        super().__init__(root)
        if label_field not in ("three_partition_label", "nine_partition_label"):
            raise ValueError(
                f"label_field must be 'three_partition_label' or 'nine_partition_label', "
                f"got {label_field}"
            )
        self.label_field = label_field
        self._meta: pd.DataFrame | None = None

    @property
    def num_classes(self) -> int:
        if self.label_field == "three_partition_label":
            return 3
        return 9   # nine-partition; we'll factorize at load time

    def download_and_prepare(self) -> None:
        if (self.root / "fitzpatrick17k.csv").exists():
            return
        raise RuntimeError(
            f"fitzpatrick17k.csv not found at {self.root}.\n"
            "Download steps:\n"
            "  1. Get fitzpatrick17k.csv from "
            "     https://github.com/mattgroh/fitzpatrick17k\n"
            "  2. Get images by following the URL column, OR contact "
            "     Matt Groh for the archived images.\n"
            "  3. Place images at {root}/images/<md5hash>.jpg "
            "     (or use the Abhishek et al. 2025 reorganized archive).\n"
            f"     Current root: {self.root}"
        )

    def _load_meta(self) -> pd.DataFrame:
        if self._meta is not None:
            return self._meta
        df = pd.read_csv(self.root / "fitzpatrick17k.csv")
        # Schema validation: required columns
        required = ["md5hash", "fitzpatrick", "three_partition_label"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise RuntimeError(
                f"fitzpatrick17k.csv is missing required columns: {missing}. "
                f"Got: {list(df.columns)}"
            )
        # Deterministic split from md5hash
        df["split"] = df["md5hash"].astype(str).apply(_stable_split_hash)
        # Attributes
        df["fst_binary"] = df["fitzpatrick"].apply(_bin_fitzpatrick)
        df["fst_full"] = pd.to_numeric(df["fitzpatrick"], errors="coerce").fillna(-1).astype(int)
        # Label
        if self.label_field == "three_partition_label":
            df["label"] = df["three_partition_label"].map(THREE_PARTITION_TO_LABEL)
        else:
            codes, _ = pd.factorize(df["nine_partition_label"])
            df["label"] = codes
        # Drop rows with missing labels (rare)
        df = df[df["label"].notna()].reset_index(drop=True)
        df["label"] = df["label"].astype(int)
        self._meta = df
        return df

    def _image_path(self, md5hash: str) -> str:
        # Try common layouts in order of preference
        for ext in ("jpg", "jpeg", "png"):
            p = self.root / "images" / f"{md5hash}.{ext}"
            if p.exists():
                return str(p)
        # Subdirectory search (slow; only used if flat layout missing)
        for ext in ("jpg", "jpeg", "png"):
            for p in self.root.rglob(f"{md5hash}.{ext}"):
                return str(p)
        # Fallback: return assumed flat path even if missing — caller will
        # handle the FileNotFoundError when attempting to open.
        return str(self.root / "images" / f"{md5hash}.jpg")

    def samples(self, split: str | None = None) -> Iterator[Sample]:
        df = self._load_meta()
        if split is not None:
            df = df[df["split"] == split]
        for _, r in df.iterrows():
            yield Sample(
                image_path=self._image_path(str(r["md5hash"])),
                label=int(r["label"]),
                attributes={
                    "fst_binary": int(r["fst_binary"]),
                    "fst_full": int(r["fst_full"]),
                },
                sample_id=str(r["md5hash"]),
                split=str(r["split"]),
            )
