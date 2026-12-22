"""Tests for the calibration-transfer diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.calibrate_lens_v3 import (
    CALIBRATION_METHODS,
    calibration_slope_intercept,
    evaluate_calibration,
    fit_calibrators,
)


def _synthetic(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, miscalibrated scores) with a known monotone distortion.

    Labels are drawn from an exactly logistic model of a latent score, while the
    returned probabilities are ``sigmoid(0.4 * latent - 0.8)``: a monotone but
    over-confident-looking distortion, so the true calibration slope is 2.5 and
    the intercept is 2.0.
    """
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 1, n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-latent)))
    prob = 1.0 / (1.0 + np.exp(-(0.4 * latent - 0.8)))
    return y, prob


def test_fit_calibrators_are_monotone_and_bounded() -> None:
    """All calibrators map scores monotonically into [0, 1]."""
    y, prob = _synthetic()
    calibrators = fit_calibrators(y, prob)
    assert set(calibrators) == set(CALIBRATION_METHODS)
    grid = np.linspace(0.0, 1.0, 101)
    for method, transform in calibrators.items():
        out = transform(grid)
        assert np.all(out >= 0.0) and np.all(out <= 1.0), method
        assert np.all(np.diff(out) >= -1e-9), f"{method} is not monotone"


def test_platt_improves_brier_and_ece_on_distorted_scores() -> None:
    """Platt scaling fitted on the same distribution should fix the distortion."""
    y, prob = _synthetic()
    calibrators = fit_calibrators(y, prob)
    raw = evaluate_calibration("MIXED", y, prob, calibrators)
    by_method = {row["method"]: row for row in raw}
    assert by_method["platt"]["brier"] < by_method["none"]["brier"]
    assert by_method["platt"]["ece_10bins"] < by_method["none"]["ece_10bins"]
    # Platt is strictly monotone, so rank-based metrics are unchanged.  Isotonic
    # can create flat segments (ties) and therefore may move AUC slightly.
    assert by_method["platt"]["roc_auc"] == pytest.approx(by_method["none"]["roc_auc"])
    assert by_method["isotonic"]["roc_auc"] >= by_method["none"]["roc_auc"] - 0.01
    assert by_method["none"]["roc_auc"] == pytest.approx(roc_auc_score(y, prob))


def test_calibration_slope_recovers_squashed_scale() -> None:
    """A score compressed by factor 0.4 has calibration slope near 1/0.4."""
    y, prob = _synthetic(n=8000)
    slope, intercept = calibration_slope_intercept(y, prob)
    assert slope == pytest.approx(2.5, abs=0.6)
    assert intercept == pytest.approx(2.0, abs=0.6)
