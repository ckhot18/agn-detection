"""Tests for CNN dihedral test-time augmentation."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from scripts.evaluate_cnn_tta_v3 import (
    DIHEDRAL,
    dihedral_batch,
    predict_plain_and_tta,
    preprocess_batch,
)


def _asymmetric_batch() -> torch.Tensor:
    """A (2, 5, 41, 41) batch with a distinctive off-centre pattern."""
    x = torch.zeros(2, 5, 41, 41)
    x[:, :, 5, 20] = 1.0
    x[:, :, 20, 30] = 2.0
    x[:, :, 35, 10] = 3.0
    return x


def test_dihedral_has_eight_unique_elements() -> None:
    """The eight advertised transforms map an asymmetric image to distinct results."""
    x = _asymmetric_batch()
    seen = set()
    for k, flip in DIHEDRAL:
        out = dihedral_batch(x, k, flip)
        assert out.shape == x.shape
        seen.add(out.numpy().tobytes())
    assert len(DIHEDRAL) == 8
    assert len(seen) == 8


def test_dihedral_composition_is_a_group() -> None:
    """Four rotations return the original, and a flip twice is the identity."""
    x = _asymmetric_batch()
    assert torch.equal(dihedral_batch(x, 4, False), x)
    flipped = dihedral_batch(x, 0, True)
    assert torch.equal(torch.flip(flipped, dims=(3,)), x)


def test_dihedral_preserves_sum_per_band() -> None:
    """Rotations and flips are isometries: per-band sums are unchanged."""
    x = _asymmetric_batch()
    for k, flip in DIHEDRAL:
        out = dihedral_batch(x, k, flip)
        assert torch.allclose(out.sum(dim=(2, 3)), x.sum(dim=(2, 3)))


def test_preprocess_batch_matches_manual_formula() -> None:
    """arcsinh then standardisation with the supplied per-band statistics."""
    images = np.array([[[[3.0]], [[-1.0]]] * 1] * 1, dtype=np.float32).reshape(1, 2, 1, 1)
    images = np.repeat(images, 5, axis=1)[:, :5]
    mean = np.zeros(5)
    std = np.ones(5)
    scale = np.full(5, 2.0)
    out = preprocess_batch(images, mean, std, scale)
    assert torch.allclose(out, torch.from_numpy(np.arcsinh(images / 2.0)))
    out_no_scale = preprocess_batch(images, mean, std, None)
    assert torch.allclose(out_no_scale, torch.from_numpy(images))


class _MeanModel(nn.Module):
    """Permutation-invariant dummy model: the mean over the whole tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(1, 2, 3))


class _CornerModel(nn.Module):
    """Orientation-sensitive dummy model: the top-left pixel of band 0."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0, 0, 0]


def _tiny_h5(tmp_path, n: int = 3) -> tuple[object, np.ndarray]:
    """Write a tiny HDF5 with random images and return (path, indices)."""
    rng = np.random.default_rng(0)
    images = rng.normal(size=(n, 5, 41, 41)).astype(np.float32)
    path = tmp_path / "tiny.h5"
    with h5py.File(path, "w") as hf:
        hf.create_dataset("images", data=images)
        hf.create_dataset("object_id", data=np.array([f"obj_{i}".encode() for i in range(n)]))
    return path, np.arange(n)


def test_tta_equals_plain_for_invariant_model(tmp_path) -> None:
    """A dihedral-invariant model gives identical plain and TTA probabilities."""
    path, indices = _tiny_h5(tmp_path)
    mean, std = np.zeros(5), np.ones(5)
    plain, tta = predict_plain_and_tta(_MeanModel(), path, indices, mean, std, None, batch_size=2)
    assert np.allclose(plain, tta)


def test_tta_averages_for_orientation_sensitive_model(tmp_path) -> None:
    """A corner-detector's TTA is the mean of the eight transformed corners."""
    path, indices = _tiny_h5(tmp_path, n=2)
    mean, std = np.zeros(5), np.ones(5)
    plain, tta = predict_plain_and_tta(_CornerModel(), path, indices, mean, std, None, batch_size=2)
    with h5py.File(path, "r") as hf:
        images = torch.from_numpy(hf["images"][:])
    expected = np.mean(
        [
            torch.sigmoid(dihedral_batch(images, k, flip)[:, 0, 0, 0]).numpy()
            for k, flip in DIHEDRAL
        ],
        axis=0,
    )
    assert np.allclose(plain, torch.sigmoid(images[:, 0, 0, 0]).numpy())
    assert np.allclose(tta, expected)
