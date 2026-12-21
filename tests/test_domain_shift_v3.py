"""Tests for scripts/run_domain_shift_v3.py."""

from __future__ import annotations

import numpy as np

from scripts.run_domain_shift_v3 import bh_fdr, feature_group


def test_feature_group_mapping() -> None:
    assert feature_group("g_bg_median") == "background_noise"
    assert feature_group("r_peak_max") == "spatial_peaks"
    assert feature_group("i_ellipticity") == "shape_morphology"
    assert feature_group("z_total_sum") == "brightness_intensity"


def test_bh_fdr_monotonic() -> None:
    pvals = np.array([0.001, 0.02, 0.5])
    adj = bh_fdr(pvals)
    assert np.all(adj >= pvals)
    assert np.all(adj <= 1.0)
