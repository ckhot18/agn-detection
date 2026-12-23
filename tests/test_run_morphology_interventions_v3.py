"""Tests for the morphology interventions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.run_morphology_interventions_v3 import (
    average_precision_safe,
    build_interventions,
    rotate90,
    roc_auc_score_safe,
    scale_second_peak,
    subsample_ids,
    top_two_peaks,
    warp_peak_separation,
)


def _two_peak_images(n: int = 2) -> np.ndarray:
    """(n, 5, 41, 41) images with two point-like sources at (14, 14) and (26, 26)."""
    yy, xx = np.mgrid[0:41, 0:41]
    src = 60.0 * np.exp(-((yy - 14) ** 2 + (xx - 14) ** 2) / (2 * 1.2**2))
    src += 35.0 * np.exp(-((yy - 26) ** 2 + (xx - 26) ** 2) / (2 * 1.2**2))
    rng = np.random.default_rng(0)
    base = 2.0 + src + rng.normal(0, 0.05, (41, 41))
    return np.repeat(base[None, None], n * 5, axis=0).reshape(n, 5, 41, 41)


def test_rotate90_four_times_is_identity() -> None:
    """Four 90-degree rotations restore the image."""
    images = _two_peak_images(1)
    out = images
    for _ in range(4):
        out = rotate90(out)
    assert np.allclose(out, images)


def test_top_two_peaks_finds_both_sources() -> None:
    """The two brightest peaks are located near the injected sources."""
    y1, x1, y2, x2 = top_two_peaks(_two_peak_images(3))
    for i in range(3):
        found = {(int(y1[i]), int(x1[i])), (int(y2[i]), int(x2[i]))}
        for (ty, tx) in [(14, 14), (26, 26)]:
            assert min(abs(fy - ty) + abs(fx - tx) for fy, fx in found) <= 2


def test_scale_second_peak_identity_and_direction() -> None:
    """Factor 1 is the identity; factor 2 brightens near the second peak only."""
    images = _two_peak_images(2)
    assert np.allclose(scale_second_peak(images, 1.0), images)
    boosted = scale_second_peak(images, 2.0)
    _, _, y2, x2 = top_two_peaks(images)
    for i in range(2):
        assert boosted[i, 0, y2[i], x2[i]] > images[i, 0, y2[i], x2[i]]
    # The first peak is farther from the patch centre and barely changes.
    y1, x1, _, _ = top_two_peaks(images)
    for i in range(2):
        assert boosted[i, 0, y1[i], x1[i]] == pytest.approx(images[i, 0, y1[i], x1[i]], rel=0.02)


def test_scale_second_peak_rejects_nonpositive_factor() -> None:
    """A non-positive amplitude is invalid."""
    with pytest.raises(ValueError):
        scale_second_peak(_two_peak_images(1), 0.0)


def test_warp_peak_separation_moves_peaks_in_expected_direction() -> None:
    """Factors above one increase and below one decrease the peak separation."""
    images = _two_peak_images(1)

    def separation(img: np.ndarray) -> float:
        y1, x1, y2, x2 = top_two_peaks(img)
        return float(np.hypot(y2[0] - y1[0], x2[0] - x1[0]))

    base = separation(images)
    assert separation(warp_peak_separation(images, 1.25)) > base
    assert separation(warp_peak_separation(images, 0.75)) < base
    assert np.allclose(warp_peak_separation(images, 1.0), images)


def test_warp_rejects_nonpositive_factor() -> None:
    """A non-positive warp factor is invalid."""
    with pytest.raises(ValueError):
        warp_peak_separation(_two_peak_images(1), -1.0)


def test_build_interventions_has_identity_control() -> None:
    """The arm dictionary always includes the identity control."""
    arms = build_interventions()
    assert "none" in arms
    images = _two_peak_images(1)
    assert np.allclose(arms["none"](images), images)
    assert len(arms) == 6


def test_subsample_ids_respects_cap_and_strata() -> None:
    """The cap is honoured and every pipeline x class stratum is represented."""
    meta = pd.DataFrame(
        {
            "pipeline_code": np.repeat(["D1", "D2"], 500),
            "class_code": np.tile(np.repeat(["L", "N"], 250), 2),
        }
    )
    mask = subsample_ids(meta, max_objects=200, seed=0)
    assert mask.sum() <= 200
    assert mask.sum() > 0
    selected = meta[mask]
    assert set(selected["pipeline_code"]) == {"D1", "D2"}
    assert set(selected["class_code"]) == {"L", "N"}


def test_subsample_ids_keeps_everything_when_under_cap() -> None:
    """A cap above the sample size is a no-op."""
    meta = pd.DataFrame({"pipeline_code": ["D1"] * 10, "class_code": ["L"] * 10})
    assert subsample_ids(meta, max_objects=100).all()
    assert subsample_ids(meta, max_objects=0).all()


def test_metric_helpers_return_nan_for_single_class() -> None:
    """Single-class inputs give NaN rather than a misleading number."""
    y = np.zeros(10, int)
    score = np.linspace(0, 1, 10)
    assert np.isnan(roc_auc_score_safe(y, score))
    assert np.isnan(average_precision_safe(y, score))
    y_sorted = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert roc_auc_score_safe(y_sorted, score) == pytest.approx(1.0)
