"""Unit tests for second-generation physics-informed lens features (v4)."""

from __future__ import annotations

import numpy as np
import pytest

from lensed_agn.lens_features_v4 import (
    MULTIBAND_REQUIRED_NAMES,
    V4_FEATURE_GROUPS,
    V4_FEATURE_NAMES,
    extract_batch_features_v4,
    extract_batch_features_v4_masked,
    extract_features_v4_from_cube,
    feature_group_v4,
    feature_schema_hash_v4,
)

PRIMARY_BAND_FLUX = np.array([1.5, 2.5, 4.0, 6.0, 9.0])
SIZE = 41


def _grid() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    return yy, xx


def _gaussian(cy: float, cx: float, sigma: float = 1.2) -> np.ndarray:
    yy, xx = _grid()
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))


def _two_source_cube(second_scale_by_band: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(123)
    cube = np.empty((5, SIZE, SIZE), dtype=np.float64)
    g1 = _gaussian(12.5, 12.5, 1.2)
    g2 = _gaussian(27.5, 27.5, 1.2)
    for band in range(5):
        cube[band] = (
            0.01
            + rng.normal(0.0, 0.004, size=(SIZE, SIZE))
            + PRIMARY_BAND_FLUX[band]
            * (2.4 * g1 + second_scale_by_band[band] * 1.7 * g2)
        )
    return cube


def _lens_arc_cube(kind: str) -> np.ndarray:
    """Central lens galaxy plus an optional two-arc or full-ring feature."""
    yy, xx = _grid()
    yc = xc = 20.0
    rr = np.hypot(yy - yc, xx - xc)
    theta = np.arctan2(yy - yc, xx - xc)
    rng = np.random.default_rng(7)
    cube = rng.normal(0.0, 0.003, (5, SIZE, SIZE)) + 0.02
    for band in range(5):
        cube[band] += PRIMARY_BAND_FLUX[band] * 3.0 * _gaussian(20.0, 20.0, 2.2)
    annulus = np.exp(-((rr - 6.5) ** 2) / (2.0 * 1.1**2))
    two_arcs = annulus * (
        np.exp(-((theta - 0.0) / 0.5) ** 2)
        + np.exp(-((theta - np.pi) / 0.5) ** 2)
    )
    if kind == "arcs":
        for band in range(5):
            cube[band] += PRIMARY_BAND_FLUX[band] ** 0.6 * 1.2 * two_arcs
    elif kind == "ring":
        for band in range(5):
            cube[band] += PRIMARY_BAND_FLUX[band] ** 0.6 * 1.2 * annulus
    return cube


def test_schema_is_unique_partitioned_and_hashed() -> None:
    assert len(V4_FEATURE_NAMES) == len(set(V4_FEATURE_NAMES))
    grouped = [name for names in V4_FEATURE_GROUPS.values() for name in names]
    assert len(grouped) == len(V4_FEATURE_NAMES)
    assert set(grouped) == set(V4_FEATURE_NAMES)
    for name in V4_FEATURE_NAMES:
        assert feature_group_v4(name) in V4_FEATURE_GROUPS
    assert len(feature_schema_hash_v4()) == 64
    assert MULTIBAND_REQUIRED_NAMES.issubset(set(V4_FEATURE_NAMES))
    with pytest.raises(ValueError, match="Unknown v4 feature"):
        feature_group_v4("definitely_not_a_v4_feature")


def test_batch_output_is_ordered_finite_and_matches_cube_extraction() -> None:
    cubes = np.stack(
        [
            _two_source_cube(np.full(5, 0.5)),
            _two_source_cube(np.array([0.5, 0.2, 0.7, 0.1, 0.9])),
            _lens_arc_cube("arcs"),
        ]
    )
    feats = extract_batch_features_v4(cubes)
    assert list(feats.keys()) == list(V4_FEATURE_NAMES)
    for i, cube in enumerate(cubes):
        single = extract_features_v4_from_cube(cube)
        assert len(single) == len(V4_FEATURE_NAMES)
        for name in V4_FEATURE_NAMES:
            assert feats[name].shape == (3,), name
            assert np.isfinite(feats[name]).all(), name
            assert float(feats[name][i]) == pytest.approx(
                float(single[name]), rel=1e-10, abs=1e-12
            ), name


def test_shape_features_are_invariant_to_per_band_affine_calibration() -> None:
    cube = _two_source_cube(np.array([0.5, 0.2, 0.7, 0.1, 0.9]))
    base = extract_features_v4_from_cube(cube)
    offsets = np.array([-0.02, 0.01, 0.03, -0.01, 0.02])
    scales = np.array([0.5, 1.0, 2.0, 0.8, 1.5])
    transformed = cube * scales[:, None, None] + offsets[:, None, None]
    other = extract_features_v4_from_cube(transformed)
    # Cross-band SED ratios deliberately use calibrated flux units and are
    # not expected to be invariant to per-band scaling; morphology is.
    scale_dependent = {
        "mg_pairs_sed_valid_count",
        "mg_allpairs_sed_corr_mean",
        "mg_allpairs_sed_corr_min",
        "mg_allpairs_sed_corr_max",
        "mg_allpairs_logratio_std_mean",
        "mg_allpairs_logratio_std_min",
        "mg_allpairs_logratio_absmean_min",
        "mg_allpairs_sed_slope_abs_mean",
        "mg_achromatic_pair_count",
        "mg_achromatic_pair_frac",
        "mg_toppair_sed_corr",
        "mg_toppair_logratio_std",
    }
    for name in V4_FEATURE_NAMES:
        if name in scale_dependent:
            continue
        assert other[name] == pytest.approx(base[name], rel=1e-5, abs=1e-6), name


def test_two_source_multiplet_sed_consistency() -> None:
    same = extract_features_v4_from_cube(_two_source_cube(np.full(5, 0.5)))
    different = extract_features_v4_from_cube(
        _two_source_cube(np.array([0.5, 0.2, 0.7, 0.1, 0.9]))
    )
    assert same["mg_cand_count"] == 2.0
    assert same["mg_cand_count_matched2"] == 2.0
    assert same["mg_toppair_sep"] == pytest.approx(15.0 * np.sqrt(2.0), abs=1.5)
    assert same["mg_toppair_sed_corr"] > 0.99
    assert same["mg_toppair_logratio_std"] < 0.02
    assert same["mg_achromatic_pair_count"] == 1.0
    assert different["mg_toppair_sed_corr"] < same["mg_toppair_sed_corr"] - 0.1
    assert different["mg_toppair_logratio_std"] > same["mg_toppair_logratio_std"] + 0.3
    assert different["mg_achromatic_pair_count"] == 0.0


def test_quad_geometry_features_describe_isolated_quad() -> None:
    rng = np.random.default_rng(99)
    cube = rng.normal(0.0, 0.003, (5, SIZE, SIZE)) + 0.02
    for band in range(5):
        for cy, cx in ((14.0, 14.0), (14.0, 26.0), (26.0, 26.0), (26.0, 14.0)):
            cube[band] += PRIMARY_BAND_FLUX[band] * 1.5 * _gaussian(cy, cx, 1.2)
    feats = extract_features_v4_from_cube(cube)
    assert feats["mg_geom_n_matched"] == 4.0
    assert feats["mg_geom_max_sep"] == pytest.approx(12.0 * np.sqrt(2.0), abs=0.8)
    assert feats["mg_geom_nn_sep_mean"] == pytest.approx(12.0, abs=0.8)
    assert feats["mg_geom_centroid_offset"] < 0.5
    assert feats["mg_geom_radial_asym"] < 0.08
    assert feats["mg_geom_angular_gap_max"] == pytest.approx(0.25, abs=0.05)
    assert feats["mg_geom_quad_iso"] == pytest.approx(np.pi / 4.0, abs=0.03)
    assert feats["mg_pairs_sed_valid_count"] == 6.0
    assert feats["mg_achromatic_pair_frac"] == 1.0


def test_lens_subtracted_arc_and_ring_features_respond() -> None:
    lens_only = extract_features_v4_from_cube(_lens_arc_cube("none"))
    lens_arcs = extract_features_v4_from_cube(_lens_arc_cube("arcs"))
    lens_ring = extract_features_v4_from_cube(_lens_arc_cube("ring"))
    assert lens_arcs["arc_resid_flux_frac"] > lens_only["arc_resid_flux_frac"] + 0.03
    assert lens_ring["arc_resid_flux_frac"] > lens_only["arc_resid_flux_frac"] + 0.05
    assert lens_ring["arc_resid_peak_snr"] > lens_only["arc_resid_peak_snr"]
    # Two diametrically opposed arcs create strong m=2 azimuthal structure.
    assert lens_arcs["az_fourier_m2_mag"] > 10.0 * lens_only["az_fourier_m2_mag"] + 0.1
    assert lens_arcs["arc_tangential_frac"] > 0.3
    assert lens_arcs["arc_az_cv"] > lens_ring["arc_az_cv"]
    assert lens_arcs["arc_az_coverage"] < lens_ring["arc_az_coverage"]
    assert lens_ring["arc_az_gap_frac"] == 0.0
    assert lens_only["arc_tangential_frac"] == 0.0


def test_scale_texture_ratios_track_source_width() -> None:
    features = {}
    for sigma in (1.2, 2.5, 4.0):
        rng = np.random.default_rng(5)
        cube = rng.normal(0.0, 0.002, (5, SIZE, SIZE)) + 0.01
        for band in range(5):
            cube[band] += PRIMARY_BAND_FLUX[band] * 2.0 * _gaussian(20.0, 20.0, sigma)
        features[sigma] = extract_features_v4_from_cube(cube)
    compact, medium, broad = features[1.2], features[2.5], features[4.0]
    assert compact["scale_ratio_s4_s1"] < medium["scale_ratio_s4_s1"] < broad["scale_ratio_s4_s1"]
    assert compact["scale_ratio_s4_s1"] < broad["scale_ratio_s4_s1"] - 0.2
    assert compact["autocorr_lag2"] < medium["autocorr_lag2"] < broad["autocorr_lag2"]
    assert compact["autocorr_lag4"] < broad["autocorr_lag4"] - 0.4
    assert compact["scale_s2_peak_count"] == 1.0


def test_constant_images_are_handled_safely() -> None:
    feats = extract_batch_features_v4(np.full((2, 5, SIZE, SIZE), 0.25))
    for name in V4_FEATURE_NAMES:
        assert np.isfinite(feats[name]).all(), name
        assert np.allclose(feats[name], 0.0), name


def test_masked_all_bands_matches_complete_exactly() -> None:
    cube = _two_source_cube(np.array([0.5, 0.2, 0.7, 0.1, 0.9]))
    complete = extract_batch_features_v4(cube[None, ...])
    masked = extract_batch_features_v4_masked(
        cube[None, ...], np.ones((1, 5), dtype=bool)
    )
    assert list(masked.keys()) == list(complete.keys())
    for name in complete:
        np.testing.assert_allclose(
            masked[name], complete[name], rtol=0.0, atol=1e-12, err_msg=name
        )


def test_missing_bands_are_ignored_and_nan_only_for_required_features() -> None:
    cube = _two_source_cube(np.array([0.5, 0.2, 0.7, 0.1, 0.9]))
    mask = np.ones((1, 5), dtype=bool)
    mask[0, [1, 3]] = False
    placeholder_zero = cube.copy()
    placeholder_zero[1] = 0.0
    placeholder_zero[3] = 0.0
    rng = np.random.default_rng(42)
    placeholder_noise = cube.copy()
    placeholder_noise[1] = rng.normal(0.0, 5.0, size=(SIZE, SIZE))
    placeholder_noise[3] = rng.normal(0.0, 5.0, size=(SIZE, SIZE))
    a = extract_batch_features_v4_masked(placeholder_zero[None, ...], mask)
    b = extract_batch_features_v4_masked(placeholder_noise[None, ...], mask)
    for name in V4_FEATURE_NAMES:
        assert not np.isinf(a[name]).any(), name
        assert np.isfinite(a[name][0]), name
        assert a[name][0] == pytest.approx(b[name][0], rel=0.0, abs=1e-12), name

    single = extract_batch_features_v4_masked(
        cube[None, ...], np.array([[True, False, False, False, False]])
    )
    for name in V4_FEATURE_NAMES:
        assert not np.isinf(single[name]).any(), name
        if name in MULTIBAND_REQUIRED_NAMES:
            assert np.isnan(single[name][0]), name
        else:
            assert np.isfinite(single[name][0]), name


def test_invalid_inputs_raise_clear_errors() -> None:
    cube = _two_source_cube(np.full(5, 0.5))
    with pytest.raises(ValueError, match="Expected images shape"):
        extract_batch_features_v4(cube[None, :4])
    with pytest.raises(ValueError, match="non-finite|NaN or infinite"):
        bad = cube[None].copy()
        bad[0, 0, 0, 0] = np.nan
        extract_batch_features_v4(bad)
    with pytest.raises(ValueError, match="band_mask must have shape"):
        extract_batch_features_v4_masked(cube[None], np.ones((1, 4), dtype=bool))
    with pytest.raises(ValueError, match="at least one available band"):
        extract_batch_features_v4_masked(cube[1:2], np.zeros((1, 5), dtype=bool))
    with pytest.raises(ValueError, match="Expected square cutouts"):
        extract_batch_features_v4(np.zeros((1, 5, 41, 39)))
