"""Tests for the band-wise feature ablation."""

from __future__ import annotations

import pytest

from lensed_agn.lens_features import LENS_FEATURE_NAMES
from scripts.band_ablation_v3 import drop_band_features


def test_drop_band_removes_only_that_band() -> None:
    """Every removed feature starts with the band prefix and nothing else is lost."""
    names = list(LENS_FEATURE_NAMES)
    kept = drop_band_features(names, "g")
    removed = [name for name in names if name not in kept]
    assert removed
    assert all(name.startswith("g_") for name in removed)
    assert all(not name.startswith("g_") for name in kept)
    # 19 per-band features exist for each band, and the stack-level ones stay.
    assert len(names) - len(kept) == 19
    assert {"peak_count", "peak_pair_sed_corr", "color_ratio_g_r"}.issubset(kept)


def test_drop_band_rejects_unknown_band() -> None:
    """Only the five LSST bands are accepted."""
    with pytest.raises(ValueError):
        drop_band_features(list(LENS_FEATURE_NAMES), "u")
