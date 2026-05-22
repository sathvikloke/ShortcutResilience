"""Reproducibility: deterministic seeding for python, numpy, and torch."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 0, deterministic_cudnn: bool = True) -> None:
    """Fix all sources of randomness we control.

    Notes
    -----
    - PyTorch's deterministic mode trades a small amount of speed for reproducibility.
    - Setting ``CUBLAS_WORKSPACE_CONFIG`` is required by some CUDA ops to be deterministic.
    - We do NOT call ``torch.use_deterministic_algorithms(True)`` because some ops we may
      use (e.g., scatter_add on CPU) lack deterministic implementations and would raise.
      Instead we set the cuDNN flags only.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng(seed: int = 0) -> np.random.Generator:
    """Return a numpy Generator with a fixed seed for local randomness needs."""
    return np.random.default_rng(seed)
