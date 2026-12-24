"""Tests for the calibration-free physical lens-model verifier features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_model_verifier import (
    VERIFIER_FEATURE_NAMES,
    VERIFIER_NAN_FEATURES,
    extract_batch_verifier_features,
    extract_features_verifier_from_cube,
    verifier_schema_hash,
)
from lensed_agn.lens_v4_datasets import build_v4_feature_specs
from scripts.train_lens_verifier_v4 import (
    align_verifier_features,
    build_verifier_feature_specs,
    select_fusion_weight,
)


def _lens_like_images(batch: int = 4) -> np.ndarray:
    """Synthetic smooth galaxy + four symmetric peaks and an annular arc."""
    yy, xx = np.mgrid[0:41, 0:41].astype(np.float64)
    yc = xc = 20.0
    rr = np.hypot(yy - yc, xx - xc)
    images = np.zeros((batch, 5, 41, 41), dtype=np.float64)
    for b in range(batch):
        for k in range(5):
            amp = 0.5 + 0.1 * b + 0.05 * k
            galaxy = 60.0 * amp * np.exp(-0.5 * (rr / 1.8) ** 2)
            arc = 8.0 * amp * np.exp(-0.5 * ((rr - 10.0) / 0.9) ** 2)
            arc = np.where(np.cos(np.arctan2(yy - yc, xx - xc)) > 0.0, arc, 0.0)
            peaks = np.zeros_like(rr)
            for dy, dx in ((0.0, -7.0), (0.0, 7.0), (-7.0, 0.0), (7.0, 0.0)):
                peaks += 35.0 * amp * np.exp(
                    -0.5 * ((yy - yc - dy) ** 2 + (xx - xc - dx) ** 2) / 0.8
                )
            noise = np.random.default_rng(100 * b + k).normal(0.0, 1.0, size=rr.shape)
            images[b, k] = galaxy + arc + peaks + noise
    return images


def test_schema_and_shapes_are_consistent() -> None:
    assert len(VERIFIER_FEATURE_NAMES) == 13
    assert len(set(VERIFIER_FEATURE_NAMES)) == 13
    assert VERIFIER_NAN_FEATURES.issubset(set(VERIFIER_FEATURE_NAMES))
    assert len(verifier_schema_hash()) == 64
    images = _lens_like_images(batch=3)
    out = extract_batch_verifier_features(images)
    assert set(out) == set(VERIFIER_FEATURE_NAMES)
    for name, values in out.items():
        assert values.shape == (3,)
        assert values.dtype == np.float64
        finite = np.isfinite(values).all()
        if name not in VERIFIER_NAN_FEATURES:
            assert finite, name
        else:
            assert np.isfinite(values).any(), name


def test_blank_image_marks_peak_geometry_nan_and_arc_zeros() -> None:
    blank = np.zeros((2, 5, 41, 41), dtype=np.float64)
    out = extract_batch_verifier_features(blank)
    for name in VERIFIER_FEATURE_NAMES:
        values = out[name]
        if name in VERIFIER_NAN_FEATURES:
            assert np.isnan(values).all(), name
        else:
            assert np.isfinite(values).all(), name
    assert out["lmv_n_peaks"].tolist() == [0.0, 0.0]
    assert out["lmv_sis_evidence"].tolist() == [0.0, 0.0]
    assert out["lmv_pair_opposition"].tolist() == [0.0, 0.0]


def test_lens_like_cutout_has_higher_arc_and_sis_evidence() -> None:
    lens_like = _lens_like_images(batch=1)
    point = lens_like.copy()
    # Point-source-like cutout: keep central galaxy only and add one peak.
    yy, xx = np.mgrid[0:41, 0:41].astype(np.float64)
    rr = np.hypot(yy - 20.0, xx - 20.0)
    point[:, :] = (
        80.0 * np.exp(-0.5 * (rr / 2.0) ** 2)[None, None, :, :]
        + np.random.default_rng(7).normal(0.0, 1.0, size=point.shape)
    )
    lens_feats = extract_batch_verifier_features(lens_like)
    point_feats = extract_batch_verifier_features(point)
    assert lens_feats["lmv_ell_arc_flux_frac"][0] > point_feats["lmv_ell_arc_flux_frac"][0]
    assert lens_feats["lmv_ell_arc_peak_snr"][0] > point_feats["lmv_ell_arc_peak_snr"][0]
    assert lens_feats["lmv_sis_evidence"][0] > 0.0


def test_verifier_is_affine_calibration_invariant_and_deterministic() -> None:
    images = _lens_like_images(batch=2)
    base = extract_batch_verifier_features(images)
    again = extract_batch_verifier_features(images.copy())
    scales = np.array([0.4, 2.5, 1.1, 7.0, 0.8])[None, :, None, None]
    offsets = np.array([12.0, -5.0, 3.0, 20.0, -7.0])[None, :, None, None]
    transformed = images * scales + offsets
    transformed_out = extract_batch_verifier_features(transformed)
    for name in VERIFIER_FEATURE_NAMES:
        np.testing.assert_allclose(base[name], again[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            base[name], transformed_out[name], rtol=1e-6, atol=1e-6, equal_nan=True
        )


def test_single_cube_wrapper_and_validation_errors() -> None:
    images = _lens_like_images(batch=1)
    single = extract_features_verifier_from_cube(images[0])
    batch_out = extract_batch_verifier_features(images)
    assert set(single) == set(VERIFIER_FEATURE_NAMES)
    for name in VERIFIER_FEATURE_NAMES:
        assert np.isclose(single[name], batch_out[name][0], equal_nan=True)
    with pytest.raises(ValueError, match="cube"):
        extract_features_verifier_from_cube(np.zeros((4, 41, 41)))
    with pytest.raises(ValueError, match="Expected images shape"):
        extract_batch_verifier_features(np.zeros((2, 4, 41, 41)))
    bad = images.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_batch_verifier_features(bad)
    with pytest.raises(ValueError, match="square"):
        extract_batch_verifier_features(np.zeros((1, 5, 40, 41)))


def test_verifier_feature_specs_append_to_v4_sets() -> None:
    base = build_v4_feature_specs()
    specs = build_verifier_feature_specs(base)
    assert set(specs) == {
        "verifier_13",
        "lens_v4_83_plus_verifier",
        "lens_v4_physics_core_plus_verifier",
    }
    assert len(specs["verifier_13"]) == len(VERIFIER_FEATURE_NAMES)
    assert [name for _, name in specs["verifier_13"]] == list(VERIFIER_FEATURE_NAMES)
    for base_name, spec_name in (
        ("lens_v4_83", "lens_v4_83_plus_verifier"),
        ("lens_v4_physics_core", "lens_v4_physics_core_plus_verifier"),
    ):
        assert len(specs[spec_name]) == len(base[base_name]) + len(
            VERIFIER_FEATURE_NAMES
        )
        assert specs[spec_name][: len(base[base_name])] == base[base_name]
        assert all(source == "verifier" for source, _ in specs[spec_name][-13:])
    with pytest.raises(ValueError, match="Unknown baseline"):
        build_verifier_feature_specs({})


def test_align_verifier_features_reorders_and_validates() -> None:
    meta = pd.DataFrame(
        {
            "object_id": ["obj_a", "obj_b", "obj_c"],
            "pipeline_code": ["D1", "D2", "D1"],
            "class_code": ["lens", "nonlens", "nonlens"],
            "label": [1, 0, 0],
        }
    )
    frame = pd.DataFrame(
        {
            "object_id": ["obj_c", "obj_a", "obj_b"],
            "pipeline_code": ["D1", "D1", "D2"],
            "class_code": ["nonlens", "lens", "nonlens"],
            "label": [0, 1, 0],
        }
    )
    for i, name in enumerate(VERIFIER_FEATURE_NAMES):
        frame[name] = [10.0 + i, 20.0 + i, 30.0 + i]
    frame.loc[0, "lmv_sis2_rms_norm"] = np.nan
    matrix = align_verifier_features(frame, meta)
    assert matrix.shape == (3, len(VERIFIER_FEATURE_NAMES))
    sis_col = VERIFIER_FEATURE_NAMES.index("lmv_sis2_rms_norm")
    assert np.isnan(matrix[2, sis_col])  # obj_c is aligned to row 2
    assert np.isclose(matrix[0, sis_col], 21.0)
    assert np.isfinite(matrix[:, VERIFIER_FEATURE_NAMES.index("lmv_n_peaks")]).all()

    # Metadata disagreement must be rejected.
    bad_meta = frame.copy()
    bad_meta.loc[0, "pipeline_code"] = "D2"
    with pytest.raises(ValueError, match="pipeline_code"):
        align_verifier_features(bad_meta, meta)

    bad_nan = frame.copy()
    bad_nan.loc[0, "lmv_n_peaks"] = np.nan
    with pytest.raises(ValueError, match="Non-finite verifier feature"):
        align_verifier_features(bad_nan, meta)

    bad_inf = frame.copy()
    bad_inf.loc[0, "lmv_n_peaks"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        align_verifier_features(bad_inf, meta)

    missing = frame.drop(columns=["lmv_ell_arc_coverage"])
    with pytest.raises(ValueError, match="missing columns"):
        align_verifier_features(missing, meta)


def test_select_fusion_weight_source_validation_rule() -> None:
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int)
    pipes = np.array(["D1", "D2", "D1", "D2", "D1", "D2", "D1", "D2"])
    perfect = y.astype(float)
    anti = 1.0 - perfect
    weight, table = select_fusion_weight(perfect, anti, y, pipes)
    # Any w > 0.5 ranks perfectly; tie-break chooses w closest to 0.5.
    assert np.isclose(weight, 0.55)
    assert table["selected"].sum() == 1
    assert len(table) == 21
    assert np.isclose(
        table.loc[table["selected"], "val_worst_pipeline_auc"].iloc[0], 1.0
    )
    # A perfect verifier should get the complement of that baseline weight.
    weight_ver, _ = select_fusion_weight(anti, perfect, y, pipes)
    assert np.isclose(weight_ver, 0.45)
    # Identical streams: all weights tie; rule prefers w closest to 0.5.
    weight_tie, _ = select_fusion_weight(perfect, perfect.copy(), y, pipes)
    assert weight_tie == 0.5
    with pytest.raises(ValueError, match="aligned"):
        select_fusion_weight(perfect, anti[:-1], y, pipes)
    with pytest.raises(ValueError, match="both classes"):
        select_fusion_weight(perfect, anti, np.zeros_like(y), pipes)
