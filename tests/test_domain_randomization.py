"""Tests for domain randomisation."""

from __future__ import annotations

import numpy as np
import pytest

from lensed_agn.domain_randomization import (
    make_domain_randomizer,
    outer_annulus_mask,
    randomize_batch,
)


def _images(n: int = 3, seed: int = 0) -> np.ndarray:
    """Smooth five-band batch with a central source and a flat sky."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:41, 0:41]
    source = 40.0 * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / (2 * 2.5**2)) + 3.0
    base = source + rng.normal(0, 0.2, (41, 41))
    return np.stack([np.stack([base for _ in range(5)]) for _ in range(n)])


def test_outer_annulus_mask_geometry() -> None:
    """The centre is excluded and the corners included."""
    mask = outer_annulus_mask(41, 41)
    assert not mask[20, 20]
    assert mask[0, 0] and mask[40, 40]


def test_randomize_batch_preserves_shape_and_finiteness() -> None:
    """Output has the input shape and no NaN/inf."""
    images = _images()
    out = randomize_batch(images, np.random.default_rng(0))
    assert out.shape == images.shape
    assert np.isfinite(out).all()


def test_randomize_batch_is_seeded() -> None:
    """The same seed gives the same transform; a different seed does not."""
    images = _images()
    a = randomize_batch(images, np.random.default_rng(7))
    b = randomize_batch(images, np.random.default_rng(7))
    c = randomize_batch(images, np.random.default_rng(8))
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_randomize_batch_changes_rendering_not_label_structure() -> None:
    """The central source stays the dominant structure after randomisation."""
    images = _images(1)
    out = randomize_batch(images, np.random.default_rng(3))
    for band in range(5):
        centre = out[0, band, 18:23, 18:23].mean()
        corner = out[0, band, :6, :6].mean()
        assert centre > corner


def test_randomize_batch_rejects_bad_input() -> None:
    """Wrong rank and non-finite pixels are rejected."""
    with pytest.raises(ValueError):
        randomize_batch(np.zeros((5, 41, 41)), np.random.default_rng(0))
    bad = _images(1)
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        randomize_batch(bad, np.random.default_rng(0))


def test_make_domain_randomizer_is_stateful_deterministic() -> None:
    """Two generators with the same seed produce the same sequence of batches."""
    images = _images()
    first = make_domain_randomizer(seed=11)
    second = make_domain_randomizer(seed=11)
    assert np.allclose(first(images), second(images))
    assert np.allclose(first(images), second(images))
