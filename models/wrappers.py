"""Concrete foundation-model wrappers used in the SHORTCUT-MED audit.

We prioritize models that are:
  (1) public weight release on HuggingFace or torchvision/timm
  (2) actually used by clinicians/researchers (cites > 100)
  (3) cover both vision-only and vision-language paradigms

Currently implemented:
  - BiomedCLIPWrapper   (Microsoft BiomedCLIP, vision encoder)
  - DINOv2Wrapper       (general-purpose ImageNet baseline; non-medical FM)
  - RandomViTWrapper    (random-init ViT — null baseline; SAS should be ~0)

Adding a new FM requires implementing 3 methods (see base.py FMWrapper).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .base import FMWrapper


# ---------------------------------------------------------------------------
# Random-init ViT — a true null baseline for sanity
# ---------------------------------------------------------------------------

class RandomViTWrapper(FMWrapper):
    """Random-init ViT-B/16 — used as a null baseline.

    A model with no learned medical signal should have *some* shortcut reliance
    purely from pixel statistics (e.g., image size, aspect ratio) but the SAS
    score on label-relevant attributes should be near zero. Useful sanity check.
    """
    name = "random_vit_b16"
    embed_dim = 768

    def __init__(self):
        from torchvision.models import vit_b_16
        self.model = vit_b_16(weights=None)
        # Replace the classifier head with identity so we get penultimate features
        self.model.heads = nn.Identity()
        self._tfm = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._tfm(image)

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        return self.model(batch)


# ---------------------------------------------------------------------------
# DINOv2 — strong general-purpose ImageNet FM via torch.hub
# ---------------------------------------------------------------------------

class DINOv2Wrapper(FMWrapper):
    """DINOv2 ViT-B/14 (Meta, ImageNet-21k self-sup)."""
    name = "dinov2_vitb14"
    embed_dim = 768

    def __init__(self):
        # torch.hub fetches weights once and caches; offline-friendly thereafter
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14",
                                    pretrained=True, trust_repo=True)
        self._tfm = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._tfm(image)

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        return self.model(batch)


# ---------------------------------------------------------------------------
# BiomedCLIP — Microsoft BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
# ---------------------------------------------------------------------------

class BiomedCLIPWrapper(FMWrapper):
    """BiomedCLIP vision encoder.

    Loaded via open_clip:
        open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
    """
    name = "biomedclip"
    embed_dim = 512

    def __init__(self):
        try:
            import open_clip
        except ImportError as e:
            raise RuntimeError(
                "BiomedCLIP requires `pip install open_clip_torch`. "
                "It's an optional dep — install it before running this FM."
            ) from e
        self.model, self._tfm = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        # We only use the image encoder
        self.model = self.model.visual

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._tfm(image)

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        feats = self.model(batch)
        # open_clip returns (features, _) for some models — handle both
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        return feats
