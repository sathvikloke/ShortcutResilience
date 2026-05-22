"""HAM10000 dermatoscopic image dataset.

Source: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
HF mirror: https://huggingface.co/datasets/marmal88/skin_cancer

Labels: 7-class skin lesion classification
Attributes:
  - sex
  - age (binned into ordinal groups)
  - localization (body site)
  - dx_type (how the diagnosis was confirmed — itself a known shortcut)

Why HAM10000:
- Open license (CC BY-NC), no credentialing
- ~10K images, fits Colab disk
- Known shortcut literature (e.g. ruler-marker shortcut, dx_type shortcut)
- Skin tone / Fitzpatrick info can be added by joining with Fitzpatrick17k labels
  for a *separate* dataset; we treat HAM10000 attributes as the within-dataset audit.

This loader expects the standard HAM10000 metadata CSV at
    {root}/HAM10000_metadata.csv
and images flat in
    {root}/HAM10000_images/{image_id}.jpg

If not present, ``download_and_prepare`` will attempt the HF mirror via
the ``datasets`` library (optional dep). A clear error message tells the user
how to manually obtain the data otherwise.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .base import AuditDataset, Sample


# Diagnosis label code to int (matches the original Tschandl 2018 metadata)
DX_TO_LABEL = {
    "akiec": 0,  # Actinic keratoses / intraepithelial carcinoma
    "bcc":   1,  # Basal cell carcinoma
    "bkl":   2,  # Benign keratosis-like lesions
    "df":    3,  # Dermatofibroma
    "mel":   4,  # Melanoma  (the clinically critical class)
    "nv":    5,  # Melanocytic nevi
    "vasc":  6,  # Vascular lesions
}
LABEL_NAMES = [k for k, _ in sorted(DX_TO_LABEL.items(), key=lambda kv: kv[1])]

# Attribute encodings
SEX_TO_INT = {"male": 0, "female": 1, "unknown": -1}
DX_TYPE_TO_INT = {"histo": 0, "follow_up": 1, "consensus": 2, "confocal": 3}
# Localization gets factorized at load time (many categories)


def _bin_age(age) -> int:
    """Bin age into 5 ordinal groups; return -1 for missing."""
    if pd.isna(age):
        return -1
    age = float(age)
    if age < 30: return 0
    if age < 45: return 1
    if age < 60: return 2
    if age < 75: return 3
    return 4


class HAM10000(AuditDataset):
    name = "ham10000"
    label_names = LABEL_NAMES
    attribute_names = ["sex", "age_bin", "dx_type", "localization_id"]

    def __init__(self, root: str | Path):
        super().__init__(root)
        self._meta: pd.DataFrame | None = None

    @property
    def num_classes(self) -> int:
        return len(LABEL_NAMES)

    def download_and_prepare(self) -> None:
        meta_csv = self.root / "HAM10000_metadata.csv"
        images_dir = self.root / "HAM10000_images"
        if meta_csv.exists() and images_dir.exists():
            return
        # Try HF datasets fallback
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError(
                f"HAM10000 not found at {self.root}. "
                "Either place HAM10000_metadata.csv and HAM10000_images/ there, "
                "or `pip install datasets` to download via HuggingFace."
            ) from e
        # The HF mirror provides PIL images; we re-export to disk for caching reuse
        ds = load_dataset("marmal88/skin_cancer", split="train")
        images_dir.mkdir(exist_ok=True)
        rows = []
        for i, ex in enumerate(ds):
            img_id = ex.get("image_id", f"HAM_{i:05d}")
            out_path = images_dir / f"{img_id}.jpg"
            if not out_path.exists():
                ex["image"].convert("RGB").save(out_path)
            rows.append({
                "image_id": img_id, "dx": ex["dx"], "dx_type": ex.get("dx_type", "unknown"),
                "age": ex.get("age", np.nan), "sex": ex.get("sex", "unknown"),
                "localization": ex.get("localization", "unknown"),
            })
        pd.DataFrame(rows).to_csv(meta_csv, index=False)

    def _load_meta(self) -> pd.DataFrame:
        if self._meta is not None:
            return self._meta
        df = pd.read_csv(self.root / "HAM10000_metadata.csv")
        # Stable train/val/test split: hash-based on image_id (deterministic, no leakage)
        df = df.copy()
        df["__h"] = df["image_id"].apply(lambda s: int(__import__("hashlib").md5(
            s.encode()).hexdigest()[:8], 16))
        # 70 / 15 / 15
        df["split"] = "train"
        df.loc[df["__h"] % 100 >= 70, "split"] = "val"
        df.loc[df["__h"] % 100 >= 85, "split"] = "test"
        df = df.drop(columns="__h")
        # Localization id from factorize
        df["localization_id"] = pd.factorize(df["localization"].fillna("unknown"))[0]
        self._meta = df
        return df

    def samples(self, split: str | None = None) -> Iterator[Sample]:
        df = self._load_meta()
        if split is not None:
            df = df[df["split"] == split]
        images_dir = self.root / "HAM10000_images"
        for _, r in df.iterrows():
            yield Sample(
                image_path=str(images_dir / f"{r['image_id']}.jpg"),
                label=DX_TO_LABEL[r["dx"]],
                attributes={
                    "sex": SEX_TO_INT.get(str(r["sex"]).lower(), -1),
                    "age_bin": _bin_age(r["age"]),
                    "dx_type": DX_TYPE_TO_INT.get(str(r["dx_type"]).lower(), -1),
                    "localization_id": int(r["localization_id"]),
                },
                sample_id=r["image_id"],
                split=r["split"],
            )
