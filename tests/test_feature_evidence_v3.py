"""Tests for the per-feature evidence analysis."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.feature_evidence_v3 import (
    directed_auc,
    permutation_importance_auc,
    univariate_auc,
)


def test_univariate_auc_handles_direction_and_constants() -> None:
    """AUC is 1 for perfect ordering, 0 for reversed, and NaN for constants."""
    y = np.array([0, 0, 1, 1])
    assert univariate_auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == pytest.approx(1.0)
    assert univariate_auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == pytest.approx(0.0)
    assert np.isnan(univariate_auc(np.zeros(4), y))
    assert np.isnan(univariate_auc(np.array([0.1, np.nan, 0.8, 0.9]), y))


def test_directed_auc_applies_source_direction() -> None:
    """A negative source direction flips the target scores before scoring."""
    y = np.array([0, 0, 1, 1])
    values = np.array([0.9, 0.8, 0.2, 0.1])  # informative in the negative direction
    assert directed_auc(values, y, 1.0) == pytest.approx(0.0)
    assert directed_auc(values, y, -1.0) == pytest.approx(1.0)


def test_permutation_importance_ranks_informative_feature_above_noise() -> None:
    """The useful column has a larger AUC drop than pure-noise columns."""
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    X = np.column_stack(
        [
            y + rng.normal(0, 0.1, n),
            rng.normal(0, 1, n),
            rng.normal(0, 1, n),
        ]
    )
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y)
    importance = permutation_importance_auc(model, X, y, n_repeats=2, seed=0)
    assert importance.shape == (3,)
    assert importance[0] > importance[1] and importance[0] > importance[2]
    # Same seed -> same shuffles -> deterministic result.
    again = permutation_importance_auc(model, X, y, n_repeats=2, seed=0)
    assert np.allclose(importance, again)
