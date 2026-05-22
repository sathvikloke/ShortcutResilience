"""Base dataset abstraction.

Every concrete dataset returns ``Sample`` tuples:
    image (PIL or tensor), label_y (int or vector), attributes (dict[str, int]),
    sample_id (str), split (str)

The audit pipeline never touches images directly after embedding extraction;
attributes (A) and labels (Y) are kept in pandas DataFrames keyed by sample_id.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class Sample:
    image_path: str
    label: int | np.ndarray   # scalar for single-label, vector for multi-label
    attributes: dict[str, int]
    sample_id: str
    split: str


class AuditDataset(ABC):
    """Abstract base for shortcut-audit datasets.

    Subclasses implement:
      - ``download_and_prepare()``: idempotent, ensures local data is present
      - ``samples()``: iterator over Sample
      - ``label_names`` / ``attribute_names`` / ``num_classes`` properties
    """
    name: str = "base"
    label_names: list[str] = []
    attribute_names: list[str] = []

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def download_and_prepare(self) -> None: ...

    @abstractmethod
    def samples(self, split: str | None = None) -> Iterator[Sample]: ...

    @property
    @abstractmethod
    def num_classes(self) -> int: ...

    def metadata_df(self, split: str | None = None) -> pd.DataFrame:
        """Return a DataFrame of (sample_id, label, *attributes, split) for all samples.
        This is what the metrics consume — never images, only Y and A vectors.
        """
        rows = []
        for s in self.samples(split=split):
            row = {"sample_id": s.sample_id, "split": s.split,
                   "image_path": s.image_path}
            if isinstance(s.label, (int, np.integer)):
                row["label"] = int(s.label)
            else:
                # multi-label: store as separate columns
                for i, v in enumerate(s.label):
                    row[f"label_{self.label_names[i] if i < len(self.label_names) else i}"] = int(v)
            row.update(s.attributes)
            rows.append(row)
        return pd.DataFrame(rows)
