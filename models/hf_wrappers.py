"""Additional FM wrappers using HuggingFace ``transformers`` AutoModel pattern.

Each of these:
  - Loads weights via ``AutoModel.from_pretrained(repo_id)`` (one-time download to
    the user's HF cache, then offline-friendly).
  - Uses an ``AutoImageProcessor`` for preprocessing — guarantees the exact same
    transforms as the model card prescribes (resize size, mean/std, etc.).
  - Returns the CLS-token (last_hidden_state[:, 0]) embedding by default.

If you want to add more FMs, the template is small (~30 lines). Pattern: subclass
``FMWrapper``, set ``name`` and ``repo_id``, override ``__init__`` to fetch model+processor.
"""
from __future__ import annotations

import torch
from PIL import Image

from .base import FMWrapper


# ---------------------------------------------------------------------------
# Generic HF AutoModel wrapper
# ---------------------------------------------------------------------------

class _HFAutoModelWrapper(FMWrapper):
    """Common machinery for FMs that load via transformers.AutoModel +
    AutoImageProcessor and produce CLS-token embeddings."""
    repo_id: str = ""
    use_pooler_output: bool = False  # some models expose .pooler_output

    def __init__(self):
        try:
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as e:
            raise RuntimeError(
                f"{self.name} requires `pip install transformers`. "
                "It's an optional dep — install it before running this FM."
            ) from e
        self.model = AutoModel.from_pretrained(self.repo_id, trust_remote_code=False)
        self.model.eval()
        self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self._infer_embed_dim()

    def _infer_embed_dim(self) -> None:
        """Run a dummy forward pass to learn the embedding dimension."""
        dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
        with torch.no_grad():
            t = self.preprocess(dummy).unsqueeze(0)
            out = self.encode(t)
        self.embed_dim = int(out.shape[-1])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        # Some processors return dict, others a BatchFeature. Both have pixel_values.
        proc = self.processor(images=image, return_tensors="pt")
        return proc["pixel_values"].squeeze(0)

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=batch)
        # Try in order: pooler_output, last_hidden_state[:,0], last_hidden_state.mean(1)
        if self.use_pooler_output and getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        if hasattr(out, "last_hidden_state"):
            lhs = out.last_hidden_state
            if lhs.ndim == 3:
                return lhs[:, 0, :]   # CLS token
            return lhs
        # Fallback: outputs is a tuple, first element is hidden states
        if isinstance(out, (tuple, list)):
            return out[0][:, 0, :] if out[0].ndim == 3 else out[0]
        raise RuntimeError(f"Could not extract embedding from {self.name} output: {type(out)}")


# ---------------------------------------------------------------------------
# RAD-DINO — Microsoft's chest-X-ray-specific DINOv2 (Pérez-García et al., NMI 2025)
# ---------------------------------------------------------------------------

class RadDINOWrapper(_HFAutoModelWrapper):
    """RAD-DINO: DINOv2-style self-supervised ViT-B/14 trained on chest X-rays.

    - 768-dim CLS embedding
    - Mean/std normalization tuned to MIMIC-CXR statistics
    - Vision-only (no text encoder)

    Source: https://huggingface.co/microsoft/rad-dino
    """
    name = "rad_dino"
    repo_id = "microsoft/rad-dino"


# ---------------------------------------------------------------------------
# DINOv2 (HF version) — general-purpose ImageNet baseline
# ---------------------------------------------------------------------------

class DINOv2HFWrapper(_HFAutoModelWrapper):
    """Facebook DINOv2 base, loaded via HF transformers.

    This is an alternative to the torch.hub-based DINOv2Wrapper in wrappers.py.
    The HF version is sometimes more reliable on Colab because it doesn't need
    git access to facebookresearch/dinov2 at runtime.

    Source: https://huggingface.co/facebook/dinov2-base
    """
    name = "dinov2_hf"
    repo_id = "facebook/dinov2-base"


# ---------------------------------------------------------------------------
# MedSigLIP — Google's medical SigLIP-448 (released 2025)
# ---------------------------------------------------------------------------

class MedSigLIPWrapper(_HFAutoModelWrapper):
    """MedSigLIP-448: Google's medical multimodal model.

    400M-param vision encoder trained on chest X-rays, dermatology, ophthalmology,
    histopathology, and CT/MRI slices. We use the vision encoder in isolation.

    Source: https://huggingface.co/google/medsiglip-448

    Notes:
      - 448x448 input — significantly slower than 224x224 models. Plan accordingly.
      - Returns pooler_output for compatibility with SigLIP's intended use.
    """
    name = "medsiglip"
    repo_id = "google/medsiglip-448"
    use_pooler_output = True


__all__ = ["RadDINOWrapper", "DINOv2HFWrapper", "MedSigLIPWrapper"]
