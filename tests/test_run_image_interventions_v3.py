"""Tests for the raw_v3 background intervention."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from lensed_agn.lens_features import LENS_FEATURE_NAMES, extract_batch_features
from scripts.run_image_interventions_v3 import (
    extract_intervened_features,
    outer_annulus_mask,
    subtract_background,
)


def _image_with_background(n: int = 2, background: float = 5.0) -> np.ndarray:
    """Return (n, 5, 41, 41) images with a flat sky and a central Gaussian."""
    yy, xx = np.mgrid[0:41, 0:41]
    gaussian = 20.0 * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / (2 * 2.0**2))
    base = background + gaussian
    return np.repeat(base[None, None, :, :], n * 5, axis=0).reshape(n, 5, 41, 41)


def test_outer_annulus_mask_selects_edges_only() -> None:
    """The centre is excluded and the corners are included."""
    mask = outer_annulus_mask(41, 41)
    assert mask.shape == (41, 41)
    assert not mask[20, 20]
    assert mask[0, 0] and mask[40, 40]
    assert mask.sum() > 50


def test_subtract_background_removes_sky_and_preserves_centre() -> None:
    """After subtraction the annulus median is ~0 and the central source remains."""
    images = _image_with_background(background=5.0)
    out = subtract_background(images)
    mask = outer_annulus_mask(41, 41)
    for i in range(images.shape[0]):
        for b in range(images.shape[1]):
            assert np.median(out[i, b][mask]) == pytest.approx(0.0, abs=1e-9)
    assert out[:, :, 20, 20].min() > 10.0  # central peak survives
    assert np.allclose(out - out.mean(axis=(2, 3), keepdims=True), images - images.mean(axis=(2, 3), keepdims=True))


def test_extract_intervened_features_matches_direct_extraction(tmp_path) -> None:
    """The 'none' intervention reproduces the plain feature extractor exactly."""
    rng = np.random.default_rng(0)
    images = rng.normal(size=(4, 5, 41, 41)).astype(np.float32)
    ids = np.array([f"obj_{i}".encode() for i in range(4)])
    h5_path = tmp_path / "tiny.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("images", data=images)
        hf.create_dataset("object_id", data=ids)

    indices = np.array([3, 1, 2, 0])
    table = extract_intervened_features(h5_path, indices, lambda x: x, batch_size=2)
    assert list(table.columns) == list(LENS_FEATURE_NAMES)
    assert len(table) == 4
    expected = extract_batch_features(images[indices].astype(np.float64))
    for name in LENS_FEATURE_NAMES:
        assert np.allclose(table[name].to_numpy(), expected[name]), name

    shifted = extract_intervened_features(h5_path, indices, subtract_background, batch_size=2)
    assert np.isfinite(shifted.to_numpy()).all()
    assert not np.allclose(shifted["g_background"], table["g_background"])
