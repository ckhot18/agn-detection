"""Tests for the cutout-pairing leakage audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.audit_cutout_pairing_v3 import (
    D2_ID_OFFSET,
    outer_region_mask,
    pair_metrics,
    parse_object_id,
    summarize_relationships,
)


def test_parse_object_id_extracts_pipeline_class_and_cutout_index() -> None:
    """The numeric ID is pipeline-specific and maps to a shared cutout index."""
    d1 = parse_object_id("D1_L00000007")
    d2 = parse_object_id("D2_N02000007")
    assert d1 == {"pipeline": "D1", "class_code": "L", "numeric_id": 7, "cutout_index": 7}
    assert d2["numeric_id"] == 2_000_007
    assert d2["cutout_index"] == 7
    assert d2["numeric_id"] - d1["numeric_id"] == D2_ID_OFFSET
    with pytest.raises(ValueError):
        parse_object_id("not_an_object")


def test_outer_region_mask_excludes_centre() -> None:
    """The central pixel is excluded and the corners are included."""
    mask = outer_region_mask(41, 41)
    assert not mask[20, 20]
    assert mask[0, 0]
    assert 0 < mask.sum() < mask.size


def test_pair_metrics_identical_and_shifted_images() -> None:
    """Identical images give perfect similarity; a shifted peak is detected."""
    rng = np.random.default_rng(0)
    image = rng.normal(size=(41, 41)) + 5.0
    header = {"RA_OBJ": 10.0, "DEC_OBJ": -20.0}
    same = pair_metrics(image, image.copy(), header, header)
    assert same["pearson_all"] == pytest.approx(1.0)
    assert same["pearson_outer"] == pytest.approx(1.0)
    assert same["background_absdiff"] == pytest.approx(0.0)
    assert same["peak_distance_px"] == pytest.approx(0.0)
    assert same["sky_separation_arcsec"] == pytest.approx(0.0)

    shifted = image.copy()
    shifted[15, 15] += 100.0
    other = pair_metrics(image, shifted, header, {"RA_OBJ": 10.0, "DEC_OBJ": -20.0})
    assert other["peak_distance_px"] > 0.0

    far = pair_metrics(image, image, header, {"RA_OBJ": 10.001, "DEC_OBJ": -20.0})
    assert far["sky_separation_arcsec"] > 1.0


def test_summarize_relationships_reports_medians_and_tests() -> None:
    """Summary has one row per relationship and a same-ID vs control test."""
    rows = []
    for relationship, value in [
        ("d1_lens_nonlens", 0.1),
        ("d1_lens_nonlens", 0.2),
        ("d1_lens_nonlens", 0.15),
        ("random_d1", 0.5),
        ("random_d1", 0.6),
        ("random_d1", 0.7),
    ]:
        row = {"relationship": relationship}
        row.update({metric: value for metric in (
            "pearson_all", "pearson_outer", "background_absdiff",
            "peak_distance_px", "sky_separation_arcsec",
        )})
        rows.append(row)
    summary = summarize_relationships(pd.DataFrame(rows))
    assert set(summary["relationship"]) == {"d1_lens_nonlens", "random_d1"}
    tests = summary.attrs["tests"]
    assert any(t["relationship"] == "d1_lens_nonlens" and t["control"] == "random_d1" for t in tests)
