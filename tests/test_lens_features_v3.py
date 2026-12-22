"""Unit tests for physics-informed multi-band lens features (Phase 12)."""

from __future__ import annotations

import numpy as np
import pytest

from lensed_agn.lens_features import (
    FEATURE_GROUPS,
    LENS_FEATURE_NAMES,
    extract_batch_features,
    extract_batch_features_masked,
    extract_features_from_cube,
    feature_group,
    feature_schema_hash,
)


def _two_source_cube(second_scale_by_band: np.ndarray) -> np.ndarray:
    """Create a deterministic 5-band two-Gaussian scene with background noise."""
    rng = np.random.default_rng(123)
    size = 41
    yy, xx = np.mgrid[0:size, 0:size].astype(float)

    def gaussian(cy: float, cx: float, sigma: float = 1.3) -> np.ndarray:
        return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))

    g1 = gaussian(13.0, 13.0)
    g2 = gaussian(27.0, 27.0)
    primary_band_flux = np.array([1.5, 2.5, 4.0, 6.0, 9.0])
    cube = np.empty((5, size, size), dtype=np.float64)
    for band in range(5):
        cube[band] = (
            0.05
            + rng.normal(0.0, 0.004, size=(size, size))
            + primary_band_flux[band] * (g1 + second_scale_by_band[band] * g2)
        )
    return cube


def test_schema_is_unique_complete_and_grouped() -> None:
    assert len(LENS_FEATURE_NAMES) == len(set(LENS_FEATURE_NAMES))
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert set(grouped) == set(LENS_FEATURE_NAMES)
    assert len(grouped) == len(LENS_FEATURE_NAMES)
    for name in LENS_FEATURE_NAMES:
        assert feature_group(name) in FEATURE_GROUPS
    assert len(feature_schema_hash()) == 64


def test_feature_group_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown lens feature name"):
        feature_group("definitely_not_a_feature")


def test_extract_batch_returns_all_finite_ordered_features() -> None:
    cube = _two_source_cube(np.full(5, 0.4))
    feats = extract_batch_features(cube[None, ...])
    assert list(feats.keys()) == list(LENS_FEATURE_NAMES)
    for name, values in feats.items():
        assert values.shape == (1,), name
        assert np.isfinite(values).all(), name
        assert float(values[0]) == float(extract_features_from_cube(cube)[name])


def test_shape_features_are_invariant_to_per_band_offset_and_scale() -> None:
    cube = _two_source_cube(np.full(5, 0.4))
    base = extract_features_from_cube(cube)
    offsets = np.array([-0.02, 0.01, 0.03, -0.01, 0.02])
    scales = np.array([0.5, 1.0, 2.0, 0.8, 1.5])
    transformed = cube * scales[:, None, None] + offsets[:, None, None]
    other = extract_features_from_cube(transformed)

    invariant_names = [
        f"{band}_{suffix}"
        for band in "grizy"
        for suffix in (
            "radial_frac_0",
            "radial_frac_1",
            "radial_frac_2",
            "radial_frac_3",
            "radial_frac_4",
            "half_light_radius_rel",
            "ellipticity",
            "asymmetry",
            "sector_cv",
            "sector_max_frac",
        )
    ]
    for name in invariant_names:
        assert other[name] == pytest.approx(base[name], rel=1e-6, abs=1e-8), name


def test_two_peaks_detected_and_same_sed_has_lower_logratio_dispersion() -> None:
    same = extract_features_from_cube(_two_source_cube(np.full(5, 0.4)))
    different = extract_features_from_cube(
        _two_source_cube(np.array([0.4, 0.2, 0.5, 0.1, 0.7]))
    )
    assert same["peak_count"] >= 2.0
    assert same["peak2_snr"] > 3.0
    assert same["peak_pair_distance"] == pytest.approx(14.0 * np.sqrt(2.0), abs=1.5)
    assert same["peak_pair_logratio_std"] < 0.15
    assert different["peak_pair_logratio_std"] > same["peak_pair_logratio_std"] + 0.1


def test_constant_image_handled_safely() -> None:
    cube = np.full((5, 41, 41), 0.25, dtype=np.float64)
    feats = extract_features_from_cube(cube)
    assert all(np.isfinite(list(feats.values())))
    assert feats["peak_count"] == 0.0
    assert feats["peak2_snr"] == 0.0
    assert feats["g_asymmetry"] == 0.0
    assert feats["g_radial_frac_0"] == 0.0


def test_invalid_inputs_raise_clear_errors() -> None:
    cube = _two_source_cube(np.full(5, 0.4))
    with pytest.raises(ValueError, match="Expected images shape"):
        extract_batch_features(cube[None, :4])
    with pytest.raises(ValueError, match="Expected square cutouts"):
        extract_batch_features(np.zeros((1, 5, 41, 39)))
    bad = cube[None].copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_batch_features(bad)


def test_masked_features_match_complete_features_when_all_bands_present() -> None:
    cube = _two_source_cube(np.array([0.4, 0.2, 0.5, 0.1, 0.7]))
    complete = extract_batch_features(cube[None, ...])
    masked = extract_batch_features_masked(cube[None, ...], np.ones((1, 5), dtype=bool))
    assert list(masked.keys()) == list(complete.keys())
    for name in complete:
        np.testing.assert_allclose(masked[name], complete[name], rtol=0.0, atol=1e-12, err_msg=name)


def test_missing_band_masks_only_dependent_features_and_stays_finite_or_nan() -> None:
    cube = _two_source_cube(np.array([0.4, 0.2, 0.5, 0.1, 0.7]))
    mask = np.ones((1, 5), dtype=bool)
    mask[0, 1] = False  # remove r band
    cube_with_placeholder = cube.copy()
    cube_with_placeholder[1] = 0.0
    masked = extract_batch_features_masked(cube_with_placeholder[None, ...], mask)
    complete = extract_batch_features(cube[None, ...])

    # Every r-band feature must be NaN, while available g-band features remain
    # identical to the complete-image computation (placeholder is ignored).
    for name in masked:
        if name.startswith("r_"):
            assert np.isnan(masked[name][0]), name
        else:
            assert not np.isinf(masked[name][0]), name
    assert masked["g_background"][0] == pytest.approx(complete["g_background"][0])
    assert masked["g_ellipticity"][0] == pytest.approx(complete["g_ellipticity"][0])
    # Ratios involving the missing r band are undefined; i-z and z-y remain.
    assert np.isnan(masked["color_ratio_g_r"][0])
    assert np.isnan(masked["color_ratio_r_i"][0])
    assert np.isfinite(masked["color_ratio_i_z"][0])
    assert np.isfinite(masked["color_ratio_z_y"][0])
    # Multi-peak dispersion is computed over the four remaining bands.
    assert np.isfinite(masked["peak_pair_logratio_std"][0])
    assert np.isfinite(masked["peak_pair_sed_corr"][0])


def test_single_band_object_returns_nan_for_undefined_multi_band_features() -> None:
    cube = _two_source_cube(np.full(5, 0.4))
    mask = np.array([[True, False, False, False, False]])
    masked = extract_batch_features_masked(cube[None, ...], mask)
    assert np.isfinite(masked["g_peak_snr"][0])
    for name in masked:
        if name.startswith(("r_", "i_", "z_", "y_")) or "color_ratio" in name:
            assert np.isnan(masked[name][0]), name
        if name in ("peak_pair_logratio_std", "peak_pair_logratio_range") or "sed_corr" in name:
            assert np.isnan(masked[name][0]), name
        assert not np.isinf(masked[name][0]), name


def test_masked_input_validation() -> None:
    cube = _two_source_cube(np.full(5, 0.4))[None, ...]
    with pytest.raises(ValueError, match="band_mask must have shape"):
        extract_batch_features_masked(cube, np.ones((1, 4), dtype=bool))
    with pytest.raises(ValueError, match="at least one available band"):
        extract_batch_features_masked(cube, np.zeros((1, 5), dtype=bool))
