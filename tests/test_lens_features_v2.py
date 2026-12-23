"""Tests for the extended invariant features."""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_features_v2 import (
    EXTENDED_FEATURE_NAMES,
    extract_batch_extended_features,
)
from scripts.extract_lens_features_v2 import extract_extended_features


def _pair_image(
    sigma: float = 1.2,
    separation: int = 12,
    amp1: float = 60.0,
    amp2: float = 35.0,
    band_scales: np.ndarray | None = None,
    second_scales: np.ndarray | None = None,
    ring_only: bool = False,
    central_galaxy: float = 25.0,
    noise: float = 0.05,
) -> np.ndarray:
    """(5, 41, 41) cutout with a central galaxy and two point-like images."""
    yy, xx = np.mgrid[0:41, 0:41]
    mid = 20
    half = separation // 2
    first = amp1 * np.exp(-((yy - (mid - half)) ** 2 + (xx - (mid - half)) ** 2) / (2 * sigma**2))
    second = amp2 * np.exp(-((yy - (mid + half)) ** 2 + (xx - (mid + half)) ** 2) / (2 * sigma**2))
    galaxy = central_galaxy * np.exp(-((yy - mid) ** 2 + (xx - mid) ** 2) / (2 * 4.0**2))
    rr = np.hypot(yy - mid, xx - mid)
    ring = np.where((rr >= 4.0) & (rr < 7.0), 40.0, 0.0)
    scales = np.ones(5) if band_scales is None else np.asarray(band_scales, dtype=float)
    second_s = np.ones(5) if second_scales is None else np.asarray(second_scales, dtype=float)
    rng = np.random.default_rng(0)
    if ring_only:
        profiles = [ring for _ in range(5)]
    else:
        profiles = [scales[b] * (galaxy + first + second_s[b] * second) for b in range(5)]
    return np.stack([profile + 2.0 + rng.normal(0.0, noise, profile.shape) for profile in profiles])


def test_schema_is_stable() -> None:
    """The advertised schema is exactly what the extractor returns."""
    out = extract_batch_extended_features(np.stack([_pair_image() for _ in range(3)]))
    assert tuple(out) == EXTENDED_FEATURE_NAMES
    assert all(values.shape == (3,) for values in out.values())
    assert all(np.isfinite(values).all() for values in out.values())


def test_achromatic_pair_has_zero_sed_slope() -> None:
    """A pair with identical per-band scaling has no chromatic trend."""
    out = extract_batch_extended_features(_pair_image()[None])
    assert out["peak_pair_sed_slope"][0] == pytest.approx(0.0, abs=0.02)


def test_chromatic_pair_recovers_injected_slope() -> None:
    """A per-band tilt of the second image is recovered as the log-ratio slope."""
    slope = 0.2
    out = extract_batch_extended_features(
        _pair_image(
            amp2=30.0,
            central_galaxy=10.0,
            second_scales=np.exp(slope * np.arange(5)),
        )[None]
    )
    assert out["peak_pair_sed_slope"][0] == pytest.approx(slope, abs=0.05)


def test_ring_fraction_high_for_ring_and_low_for_point_source() -> None:
    """Mid-annulus light dominates for a ring and not for a compact source."""
    ring = extract_batch_extended_features(_pair_image(ring_only=True)[None])
    compact = extract_batch_extended_features(
        _pair_image(separation=2, sigma=0.8, central_galaxy=0.0)[None]
    )
    assert ring["ring_frac_mid"][0] > 0.5
    assert compact["ring_frac_mid"][0] < ring["ring_frac_mid"][0]


def test_color_radial_gradient_zero_for_grey_profile() -> None:
    """A source with the same spectral shape at all radii has no gradient."""
    out = extract_batch_extended_features(_pair_image()[None])
    assert out["color_radial_gradient"][0] == pytest.approx(0.0, abs=0.05)


def test_color_radial_gradient_nonzero_for_radial_color_change() -> None:
    """Different inner/outer spectral shapes produce a non-zero gradient."""
    yy, xx = np.mgrid[0:41, 0:41]
    rr = np.hypot(yy - 20, xx - 20)
    inner = np.exp(-(rr**2) / (2 * 3.0**2))
    outer = np.exp(-((rr - 9) ** 2) / (2 * 2.0**2))
    image = np.stack([10.0 * inner + 1.0 * outer, 1.0 * inner + 10.0 * outer] + [inner] * 3)
    out = extract_batch_extended_features(image[None])
    assert abs(out["color_radial_gradient"][0]) > 0.25


def test_peak2_detection_fraction_counts_detected_bands() -> None:
    """The fraction is one when the second image is bright in every band."""
    out = extract_batch_extended_features(_pair_image()[None])
    assert out["peak2_band_detection_frac"][0] == pytest.approx(1.0)
    faint = _pair_image(
        second_scales=np.array([1.0, 1.0, 1e-3, 1e-3, 1e-3]), central_galaxy=0.0
    )
    out_faint = extract_batch_extended_features(faint[None])
    assert 0.0 < out_faint["peak2_band_detection_frac"][0] < 1.0


def test_einstein_proxy_grows_with_separation() -> None:
    """A wider image pair gives a larger separation over deflector size."""
    close = extract_batch_extended_features(_pair_image(separation=8)[None])
    wide = extract_batch_extended_features(_pair_image(separation=16)[None])
    assert wide["peak_pair_einstein_proxy"][0] > close["peak_pair_einstein_proxy"][0]


def test_extractor_rejects_bad_input() -> None:
    """Wrong rank or non-finite pixels are rejected."""
    with pytest.raises(ValueError):
        extract_batch_extended_features(np.zeros((5, 41, 41)))
    bad = _pair_image()[None]
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_batch_extended_features(bad)


def test_extraction_script_writes_only_complete_objects(tmp_path) -> None:
    """The parquet has one row per complete object and the full schema."""
    rng = np.random.default_rng(0)
    n = 4
    images = np.stack([_pair_image() for _ in range(n)]).astype(np.float32)
    images += rng.normal(0, 0.01, images.shape).astype(np.float32)
    ids = [f"obj_{i}" for i in range(n)]
    h5_path = tmp_path / "tiny.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("images", data=images)
        hf.create_dataset("object_id", data=np.array([i.encode() for i in ids]))
    manifest = pd.DataFrame(
        {
            "object_id": ids,
            "is_complete_5band": [True, True, False, True],
        }
    )
    manifest_path = tmp_path / "manifest.parquet"
    manifest.to_parquet(manifest_path)
    out_path = tmp_path / "extra.parquet"
    frame = extract_extended_features(h5_path, manifest_path, out_path, batch_size=2)
    assert len(frame) == 3
    assert list(frame.columns) == ["object_id", *EXTENDED_FEATURE_NAMES]
    assert set(frame["object_id"]) == {"obj_0", "obj_1", "obj_3"}
    assert out_path.is_file()
