"""Tests for the operational-reliability analysis."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from scripts.operational_evaluation_v3 import (
    precision_at_flag_rate,
    prevalence_precision,
    weighted_precision_recall,
)


def _toy_scores(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return balanced-ish labels and informative but overlapping scores."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    prob = np.clip(0.5 + 0.25 * y + rng.normal(0, 0.15, n), 0.0, 1.0)
    return y, prob


def test_weighted_curve_reduces_to_standard_ap_at_half_prevalence() -> None:
    """At prevalence 0.5 the weighted AP equals sklearn's AP with the same weights."""
    y, prob = _toy_scores()
    weights = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))
    _, _, ap = weighted_precision_recall(y, prob, 0.5)
    assert ap == pytest.approx(
        average_precision_score(y, prob, sample_weight=weights), abs=1e-6
    )


def test_lower_prevalence_reduces_precision_and_ap() -> None:
    """Precision and AP shrink as lenses become rarer; recall is unchanged."""
    y, prob = _toy_scores()
    precision_50, recall_50, ap_50 = weighted_precision_recall(y, prob, 0.5)
    precision_1, recall_1, ap_1 = weighted_precision_recall(y, prob, 0.01)
    assert ap_1 < ap_50
    assert np.all(precision_1 <= precision_50 + 1e-9)
    assert recall_1[0] == pytest.approx(recall_50[0])


def test_prevalence_precision_limits_and_monotonicity() -> None:
    """Precision tends to 1 at prevalence 1, to 0 at prevalence 0, and increases with prevalence."""
    recall, fpr = 0.8, 0.01
    assert prevalence_precision(recall, fpr, 1.0) == pytest.approx(1.0)
    assert prevalence_precision(recall, fpr, 0.0) == pytest.approx(0.0)
    values = [prevalence_precision(recall, fpr, pi) for pi in (0.01, 0.05, 0.1, 0.5)]
    assert values == sorted(values)


def test_precision_at_flag_rate_uses_score_quantile() -> None:
    """Flagging everything recovers all positives; a tiny rate picks top scores."""
    y, prob = _toy_scores()
    precision, recall, fpr, threshold = precision_at_flag_rate(y, prob, 1.0)
    assert recall == pytest.approx(1.0)
    assert precision == pytest.approx(y.mean())
    assert fpr == pytest.approx(1.0)
    _, small_recall, small_fpr, small_threshold = precision_at_flag_rate(y, prob, 0.05)
    assert small_threshold > threshold
    assert small_recall < recall
    assert small_fpr < fpr


def test_weighted_curve_rejects_invalid_prevalence() -> None:
    """Prevalence must be strictly between 0 and 1."""
    y, prob = _toy_scores()
    with pytest.raises(ValueError):
        weighted_precision_recall(y, prob, 0.0)
    with pytest.raises(ValueError):
        weighted_precision_recall(y, prob, 1.0)
