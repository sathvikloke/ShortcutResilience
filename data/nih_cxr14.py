"""NIH ChestX-ray14 dataset.

Source: https://nihcc.app.box.com/v/ChestXray-NIHCC (open access, no credentialing)
Mirror: also via HuggingFace at alkzar90/NIH-Chest-X-ray-dataset (faster for Colab)

Labels: 14-pathology multi-label (Atelectasis, Cardiomegaly, Effusion, Infiltration,
Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis,
Pleural_Thickening, Hernia)
Plus a "No Finding" class implicit when all 14 are 0.

Attributes (all derivable from Data_Entry_2017.csv):
- patient_age (binned)
- patient_sex (M/F)
- view_position (PA / AP) — known to correlate with severity / care setting
- patient_id (used for stable splits, NOT as an attribute)

Known shortcuts in this dataset (Zech et al. 2018, DeGrave et al. 2021):
- "Hospital marker" L/R laterality token — varies by institution sub-source
- AP vs PA view confounded with patient mobility/severity
- Age strongly correlates with cardiomegaly (legitimate), pneumonia, etc.

Expected files at root:
  Data_Entry_2017.csv
  images_001/images/*.png  ... images_012/images/*.png
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .base import AuditDataset, Sample


PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]


def _bin_age(age: float) -> int:
    if pd.isna(age) or age < 0 or age > 120:
        return -1
    if age < 30: return 0
    if age < 50: return 1
    if age < 70: return 2
    return 3


def _stable_split(patient_id: str) -> str:
    """Patient-level deterministic split: 70/15/15."""
    h = int(hashlib.md5(str(patient_id).encode()).hexdigest()[:8], 16)
    bucket = h % 100
    if bucket < 70: return "train"
    if bucket < 85: return "val"
    return "test"


class NIHChestXray14(AuditDataset):
    name = "nih_cxr14"
    label_names = PATHOLOGIES
    attribute_names = ["sex", "age_bin", "view_position"]

    def __init__(self, root: str | Path):
        super().__init__(root)
        self._meta: pd.DataFrame | None = None

    @property
    def num_classes(self) -> int:
        return len(PATHOLOGIES)

    def download_and_prepare(self) -> None:
        if (self.root / "Data_Entry_2017.csv").exists():
            return
        raise RuntimeError(
            f"NIH-CXR14 not found at {self.root}. "
            "Download Data_Entry_2017.csv and images_001..012 from "
            "https://nihcc.app.box.com/v/ChestXray-NIHCC or use the HF mirror "
            "alkzar90/NIH-Chest-X-ray-dataset."
        )

    def _load_meta(self) -> pd.DataFrame:
        if self._meta is not None:
            return self._meta
        df = pd.read_csv(self.root / "Data_Entry_2017.csv")
        # Multi-label vector
        labels_split = df["Finding Labels"].str.split("|")
        for p in PATHOLOGIES:
            df[f"label_{p}"] = labels_split.apply(lambda lst: int(p in lst))
        df["sex"] = df["Patient Sex"].map({"M": 0, "F": 1}).fillna(-1).astype(int)
        df["age_bin"] = df["Patient Age"].apply(_bin_age)
        df["view_position"] = df["View Position"].map({"PA": 0, "AP": 1}).fillna(-1).astype(int)
        df["split"] = df["Patient ID"].astype(str).apply(_stable_split)
        self._meta = df
        return df

    def _image_path(self, image_index: str) -> str:
        # Images are in images_001..012/images/. We don't know which folder a priori
        # without the original split listing, so we glob lazily via Path.
        for k in range(1, 13):
            p = self.root / f"images_{k:03d}" / "images" / image_index
            if p.exists():
                return str(p)
        # Fallback: assume all images flattened
        return str(self.root / "images" / image_index)

    def samples(self, split: str | None = None) -> Iterator[Sample]:
        df = self._load_meta()
        if split is not None:
            df = df[df["split"] == split]
        for _, r in df.iterrows():
            label_vec = np.array([int(r[f"label_{p}"]) for p in PATHOLOGIES], dtype=np.int64)
            yield Sample(
                image_path=self._image_path(r["Image Index"]),
                label=label_vec,
                attributes={
                    "sex": int(r["sex"]), "age_bin": int(r["age_bin"]),
                    "view_position": int(r["view_position"]),
                },
                sample_id=str(r["Image Index"]),
                split=r["split"],
            )
