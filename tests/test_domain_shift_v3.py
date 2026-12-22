"""Tests for scripts/run_domain_shift_v3.py."""

from __future__ import annotations

import numpy as np

import pytest

from lensed_agn.schema import E1_FEATURE_NAMES
from scripts.run_domain_shift_v3 import bh_fdr, feature_group


def test_feature_group_mapping() -> None:
    assert feature_group("g_background") == "background_noise"
    assert feature_group("z_background") == "background_noise"
    assert feature_group("g_noise_mad") == "background_noise"
    assert feature_group("i_peak_snr") == "spatial_peaks"
    assert feature_group("detected_peak_count") == "spatial_peaks"
    assert feature_group("nearest_peak_to_centre_px") == "spatial_peaks"
    assert feature_group("i_ellipticity") == "shape_morphology"
    assert feature_group("r_radial_rms") == "shape_morphology"
    assert feature_group("g_central_aperture_r5") == "brightness_intensity"


def test_all_56_e1_features_have_valid_group() -> None:
    valid_groups = {"background_noise", "spatial_peaks", "shape_morphology", "brightness_intensity"}
    assert len(E1_FEATURE_NAMES) == 56
    groups = [feature_group(name) for name in E1_FEATURE_NAMES]
    assert all(g in valid_groups for g in groups)
    assert set(groups) == valid_groups


def test_feature_group_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown E1 feature name"):
        feature_group("unknown_feature")


def test_bh_fdr_monotonic() -> None:
    pvals = np.array([0.001, 0.02, 0.5])
    adj = bh_fdr(pvals)
    assert np.all(adj >= pvals)
    assert np.all(adj <= 1.0)
