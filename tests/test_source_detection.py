import numpy as np
import pytest

from lensed_agn.source_detection import detect_band_candidates


def test_candidate_detection_returns_finite_diagnostics_for_compact_signal():
    y, x = np.mgrid[:41, :41]
    image = 0.2 * np.random.default_rng(7).normal(size=(41, 41))
    image += 12.0 * np.exp(-((x - 20.0) ** 2 + (y - 20.0) ** 2) / (2.0 * 1.2**2))

    result = detect_band_candidates(image)

    assert result.residual.shape == (41, 41)
    assert result.background.shape == (41, 41)
    assert result.rms.shape == (41, 41)
    assert result.diagnostics["segmentation_candidate_count"] >= 1
    assert np.isfinite(result.diagnostics["median_background_statistic"])
    assert np.isfinite(result.diagnostics["median_background_rms_statistic"])


def test_candidate_detection_rejects_all_invalid_image():
    with pytest.raises(ValueError, match="no finite pixels"):
        detect_band_candidates(np.full((41, 41), np.nan))
