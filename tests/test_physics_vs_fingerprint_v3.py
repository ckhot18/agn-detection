"""Tests for the physics-versus-fingerprint decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from lensed_agn.fingerprint import (
    effective_sample_size,
    explained_fraction,
    fit_style_only_lens_model,
    overlap_weights,
    safe_auc,
    source_quantile_bins,
    stratified_auc_table,
    style_explained_variance,
    style_lens_auc,
    weighted_mean_auc,
)
from scripts.physics_vs_fingerprint_v3 import analyse_setting, load_predictions


def _balanced_labels(n: int = 400) -> np.ndarray:
    """Alternating binary labels."""
    return np.tile([0, 1], n // 2)


def test_source_quantile_bins_uses_source_edges() -> None:
    """Target values are assigned by source quantiles, not target quantiles."""
    source = np.linspace(0.0, 1.0, 101)
    target = np.array([-0.5, 0.05, 0.55, 1.5])
    bins, interior = source_quantile_bins(source, target, n_bins=4)
    assert len(interior) == 3
    assert bins[0] == 0 and bins[-1] == 3
    assert bins[1] == 0 and bins[2] == 2


def test_overlap_weights_identity_when_distributions_match() -> None:
    """Equal source/target bin masses keep every weight at one."""
    bins = np.repeat(np.arange(5), 20)
    weights = overlap_weights(bins, bins.copy(), n_bins=5)
    assert np.allclose(weights, 1.0)
    assert effective_sample_size(weights) == pytest.approx(len(weights))


def test_overlap_weights_downweights_target_only_and_drops_empty_bins() -> None:
    """Target-heavy bins are down-weighted; bins without source mass get zero."""
    source = np.array([0] * 80 + [1] * 20)
    target = np.array([0] * 20 + [1] * 80 + [2] * 10)
    weights = overlap_weights(source, target, n_bins=3)
    assert weights[:20].mean() == pytest.approx(1.0)  # target under-represented
    assert weights[20:100].mean() == pytest.approx(0.2 / (80 / 110))
    assert np.allclose(weights[100:], 0.0)  # source has no bin 2


def test_effective_sample_size_penalises_unequal_weights() -> None:
    """ESS equals n for equal weights and is lower for skewed ones."""
    assert effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    skewed = np.array([1.0] * 9 + [0.0])
    assert effective_sample_size(skewed) == pytest.approx(9.0)


def test_stratified_auc_table_reports_class_balance_and_perfect_auc() -> None:
    """A perfect score gives AUC 1 in every mixed bin."""
    rng = np.random.default_rng(0)
    style = rng.normal(size=500)
    y = rng.integers(0, 2, size=500)
    rows = stratified_auc_table(y, y.astype(float), style, n_bins=5, min_bin_objects=10)
    assert len(rows) == 5
    assert all(row["auc"] == pytest.approx(1.0) for row in rows)
    assert sum(row["n"] for row in rows) == 500
    assert sum(row["n_lens"] for row in rows) == int(y.sum())


def test_stratified_auc_table_marks_single_class_bins_nan() -> None:
    """Bins with one class are reported but have NaN AUC."""
    style = np.arange(100, dtype=float)
    y = np.array([1] * 50 + [0] * 50)
    rows = stratified_auc_table(y, style, style, n_bins=2, min_bin_objects=10)
    assert all(not np.isfinite(row["auc"]) for row in rows)


def test_weighted_mean_auc_ignores_nan_and_zero_weight() -> None:
    """Only finite AUCs with positive weight contribute."""
    rows = [
        {"auc": 0.9},
        {"auc": float("nan")},
        {"auc": 0.5},
    ]
    value = weighted_mean_auc(rows, np.array([1.0, 5.0, 3.0]))
    assert value == pytest.approx((0.9 * 1.0 + 0.5 * 3.0) / 4.0)


def test_explained_fraction_extremes() -> None:
    """Residual at chance means fully explained; equal residual means zero."""
    assert explained_fraction(0.9, 0.5) == pytest.approx(1.0)
    assert explained_fraction(0.9, 0.9) == pytest.approx(0.0)
    assert explained_fraction(0.9, 0.7) == pytest.approx(0.5)
    assert np.isnan(explained_fraction(0.5, 0.5))


def test_style_only_lens_model_learns_separable_signal() -> None:
    """A style score that separates classes yields high held-out AUC."""
    rng = np.random.default_rng(1)
    style = np.concatenate([rng.normal(-2, 1, 200), rng.normal(2, 1, 200)])
    y = np.concatenate([np.zeros(200, int), np.ones(200, int)])
    order = rng.permutation(len(y))
    style, y = style[order], y[order]
    model = fit_style_only_lens_model(style[:300], y[:300])
    auc = style_lens_auc(model, style[300:], y[300:])
    assert auc > 0.8


def test_style_only_lens_model_requires_two_classes() -> None:
    """Fitting with one class raises a clear error."""
    with pytest.raises(ValueError):
        fit_style_only_lens_model(np.zeros(10), np.zeros(10, int))


def test_style_explained_variance_detects_linear_dependence() -> None:
    """A lens score that is a linear function of style has R^2 = 1."""
    style = np.linspace(-2, 2, 100)
    assert style_explained_variance(3.0 * style + 1.0, style) == pytest.approx(1.0)
    rng = np.random.default_rng(2)
    noise = rng.normal(size=2000)
    assert style_explained_variance(noise, rng.normal(size=2000)) < 0.01


def test_safe_auc_nan_for_single_class_and_supports_weights() -> None:
    """Single-class inputs give NaN; weights are forwarded."""
    assert np.isnan(safe_auc(np.zeros(5, int), np.arange(5.0)))
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.4, 0.35, 0.8])
    weighted = safe_auc(y, score, sample_weight=np.array([1.0, 1.0, 1.0, 2.0]))
    assert np.isfinite(weighted)


def test_load_predictions_rejects_duplicates(tmp_path) -> None:
    """Duplicate object IDs in a saved prediction table are an error."""
    frame = pd.DataFrame(
        {
            "object_id": ["a", "a"],
            "label": [0, 1],
            "prob": [0.2, 0.7],
            "pipeline_code": ["D1", "D1"],
        }
    )
    path = tmp_path / "preds.parquet"
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(path)


def test_analyse_setting_separates_pure_style_classifier() -> None:
    """A lens score equal to the style score has ~chance within-style AUC."""
    rng = np.random.default_rng(3)
    n = 600
    pipeline = np.where(rng.random(n) < 0.5, "D1", "D2")
    # Style separates pipelines almost perfectly.
    style = np.where(pipeline == "D2", rng.normal(1.5, 0.5, n), rng.normal(-1.5, 0.5, n))
    # Labels depend on style, so style alone is highly predictive in-distribution.
    labels = (rng.random(n) < 1.0 / (1.0 + np.exp(-2.0 * style))).astype(int)
    predictions = pd.DataFrame(
        {
            "object_id": [f"obj_{i}" for i in range(n)],
            "label": labels,
            "prob": 1.0 / (1.0 + np.exp(-style)),  # lens score is a monotone style function
            "pipeline_code": pipeline,
            "class_code": np.where(labels == 1, "L", "N"),
        }
    )
    # Style-only lens model: within one pipeline style is constant, so the
    # label relation is weak; fit on a held-out-ish slice for the test.
    style_lens_model = LogisticRegression().fit(style.reshape(-1, 1), labels)
    summary, bins = analyse_setting(
        "MIXED",
        predictions,
        style,
        style[pipeline == "D1"],
        style_lens_model,
        n_bins=5,
        n_boot=20,
        seed=0,
    )
    assert summary["overall_auc"] > 0.9
    assert summary["within_style_auc"] < 0.6
    assert summary["explained_fraction_within"] > 0.7
    assert len(bins) == 10  # 5 bins for all objects + 5 matched target bins
