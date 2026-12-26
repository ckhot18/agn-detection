"""Unit tests for Phase 11 CNN preprocessing, dihedral augmentation, and model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.cnn_data import apply_dihedral_transform, fit_arcsinh_scale  # noqa: E402
from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402


def test_arcsinh_scale_and_dihedral_transform() -> None:
    """Verify train-only arcsinh scale safeguard and 5-band dihedral transform."""
    imgs = np.zeros((10, 5, 41, 41), dtype=np.float32)
    scales = fit_arcsinh_scale(imgs, eps=1e-4)
    assert scales.shape == (5, 1, 1)
    assert np.all(scales >= 1e-4)

    x = torch.randn(5, 41, 41)
    x_rot = apply_dihedral_transform(x, k_rot=1, flip_h=True, flip_v=False)
    assert x_rot.shape == (5, 41, 41)
    assert torch.isfinite(x_rot).all()


def test_compact_cnn_embeddings_and_logits() -> None:
    """Verify CompactFiveBandCNN embedding and logit output shapes."""
    model = CompactFiveBandCNN()
    x = torch.randn(4, 5, 41, 41)
    emb = model.forward_embeddings(x)
    logits = model(x)
    assert emb.shape == (4, 128)
    assert logits.shape == (4,)
