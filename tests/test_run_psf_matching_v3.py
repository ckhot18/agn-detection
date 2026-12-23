"""Tests for the matched-PSF intervention."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scripts.run_psf_matching_v3 import (
    estimate_pipeline_psf,
    make_psf_matching,
    matched_blur_sigmas,
    peak_psf_sigma,
)


def _gaussian_cutout(sigma: float, amplitude: float = 50.0, background: float = 3.0) -> np.ndarray:
    """41x41 cutout with a central Gaussian and a flat sky."""
    yy, xx = np.mgrid[0:41, 0:41]
    return background + amplitude * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / (2 * sigma**2))


def test_peak_psf_sigma_recovers_known_width() -> None:
    """The second-moment estimate is close to the injected Gaussian sigma."""
    for sigma in (1.0, 2.0, 3.0):
        estimate = peak_psf_sigma(_gaussian_cutout(sigma))
        assert estimate == pytest.approx(sigma, abs=0.35)


def test_peak_psf_sigma_is_background_invariant() -> None:
    """A constant sky offset does not change the estimate."""
    a = peak_psf_sigma(_gaussian_cutout(2.0, background=0.0))
    b = peak_psf_sigma(_gaussian_cutout(2.0, background=17.0))
    assert a == pytest.approx(b, abs=1e-6)


def test_peak_psf_sigma_nan_for_flat_image() -> None:
    """No positive peak means no estimate."""
    assert np.isnan(peak_psf_sigma(np.ones((41, 41))))


def test_matched_blur_sigmas_blurs_only_the_sharper_pipeline() -> None:
    """The kernel is sqrt(target^2 - source^2), clipped at zero."""
    match = matched_blur_sigmas(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]))
    assert match[0] == pytest.approx(np.sqrt(8.0))
    assert match[1] == 0.0
    assert match[2] == 0.0


def test_matched_blur_sigmas_rejects_mismatched_shapes() -> None:
    """Shapes must agree."""
    with pytest.raises(ValueError):
        matched_blur_sigmas(np.ones(2), np.ones(3))


def test_psf_matching_intervention_matches_target_width() -> None:
    """Blurring a sharp image by the matched kernel reproduces the target sigma."""
    images = np.repeat(_gaussian_cutout(1.0)[None, None, :, :], 5, axis=1)
    target = peak_psf_sigma(_gaussian_cutout(3.0))
    source = peak_psf_sigma(_gaussian_cutout(1.0))
    intervention = make_psf_matching(np.full(5, matched_blur_sigmas(np.array([source]), np.array([target]))[0]))
    out = intervention(images)
    assert peak_psf_sigma(out[0, 0]) == pytest.approx(target, abs=0.35)


def test_psf_matching_preserves_flux() -> None:
    """Gaussian smoothing conserves total flux away from the edges."""
    rng = np.random.default_rng(0)
    images = rng.normal(size=(2, 5, 41, 41)) + 10.0
    out = make_psf_matching(np.full(5, 1.0))(images)
    assert np.allclose(out.sum(axis=(2, 3)), images.sum(axis=(2, 3)), rtol=0.05)


def test_make_psf_matching_validates_shape() -> None:
    """The kernel must have one value per band."""
    with pytest.raises(ValueError):
        make_psf_matching(np.ones(3))


def test_estimate_pipeline_psf_on_tiny_hdf5(tmp_path) -> None:
    """Per-band medians recover the injected width from an HDF5 file."""
    rng = np.random.default_rng(1)
    n = 6
    images = np.stack(
        [np.stack([_gaussian_cutout(2.0) for _ in range(5)]) for _ in range(n)]
    ).astype(np.float32)
    images += rng.normal(0, 0.01, images.shape).astype(np.float32)
    ids = [f"obj_{i}" for i in range(n)]
    h5_path = tmp_path / "tiny.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("images", data=images)
        hf.create_dataset("object_id", data=np.array([i.encode() for i in ids]))
    index = {oid: i for i, oid in enumerate(ids)}
    estimates = estimate_pipeline_psf(h5_path, ids, index, sample=n)
    for band in estimates:
        assert estimates[band] == pytest.approx(2.0, abs=0.35)
