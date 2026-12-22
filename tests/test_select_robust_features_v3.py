"""Tests for domain-robust feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.select_robust_features_v3 import (
    compute_feature_scores,
    select_random_k,
    select_top_k,
)


def _toy_training_data(n: int = 300, seed: int = 0):
    """Three features with controlled discrimination and domain shift.

    - ``stable``: strongly separates classes, identical distribution in D1/D2.
    - ``shifted``: strongly separates classes, but D1 and D2 are offset by 5.
    - ``noise``: unrelated to the label and to the pipeline.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    pipeline = np.where(np.arange(n) % 2 == 0, "D1", "D2")
    stable = y + rng.normal(0, 0.1, n)
    shifted = y + rng.normal(0, 0.1, n) + np.where(pipeline == "D2", 5.0, 0.0)
    noise = rng.normal(0, 1, n)
    X = np.column_stack([stable, shifted, noise])
    return X, y, pipeline, ["stable", "shifted", "noise"]


def test_compute_feature_scores_prefers_discriminative_and_stable_features() -> None:
    """A stable discriminative feature outranks a shifted one and pure noise."""
    X, y, pipeline, names = _toy_training_data()
    scores = compute_feature_scores(X, y, pipeline, names).set_index("feature")
    assert scores.loc["stable", "stability_score"] > scores.loc["shifted", "stability_score"]
    assert scores.loc["stable", "stability_score"] > scores.loc["noise", "stability_score"]
    assert scores.loc["shifted", "ks_stat"] > 0.8  # the pipeline offset is visible
    assert scores.loc["stable", "ks_stat"] < 0.2
    assert scores.loc["stable", "univariate_auc"] > 0.9


def test_compute_feature_scores_rejects_missing_pipeline_or_nans() -> None:
    """Selection requires two pipelines in training data and no missing values."""
    X, y, pipeline, names = _toy_training_data()
    with pytest.raises(ValueError, match="two pipelines"):
        compute_feature_scores(X, y, np.array(["D1"] * len(y)), names)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_feature_scores(X_nan, y, pipeline, names)


def test_select_top_k_and_random_k_are_deterministic() -> None:
    """Top-k follows the ranking; the random control is reproducible and sized."""
    X, y, pipeline, names = _toy_training_data()
    scores = compute_feature_scores(X, y, pipeline, names)
    assert select_top_k(scores, 2)[0] == "stable"
    assert select_top_k(scores, 2) == select_top_k(scores, 2)
    assert select_random_k(names, 2, seed=7) == select_random_k(names, 2, seed=7)
    assert len(select_random_k(names, 2, seed=7)) == 2
    with pytest.raises(ValueError):
        select_top_k(scores, 0)


def test_scores_frame_has_expected_columns() -> None:
    """The scores table is CSV-friendly and sorted by descending stability."""
    X, y, pipeline, names = _toy_training_data()
    scores = compute_feature_scores(X, y, pipeline, names)
    assert list(scores.columns) == ["feature", "univariate_auc", "ks_stat", "stability_score"]
    assert isinstance(scores, pd.DataFrame)
    assert scores["stability_score"].is_monotonic_decreasing
