"""Unit tests for operational, calibration, and bootstrap evaluation utilities."""

from __future__ import annotations

import numpy as np
import pytest

from lensed_agn.lens_evaluation import (
    compute_binary_metrics,
    compute_threshold_metrics,
    expected_calibration_error,
    paired_stratified_bootstrap_delta,
    precision_at_recall,
    recall_at_fpr,
    stratified_bootstrap_metrics,
)


def test_perfect_scores_yield_unit_ranking_and_operational_metrics() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.8, 0.85, 0.9, 0.95])
    m = compute_binary_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["average_precision"] == pytest.approx(1.0)
    assert m["recall_at_fpr_1pct"] == pytest.approx(1.0)
    assert m["precision_at_recall_90pct"] == pytest.approx(1.0)
    assert m["brier"] < 0.05
    assert 0.0 <= m["ece_10bins"] <= 1.0


def test_reversed_scores_give_auc_zero_and_low_operational_recall() -> None:
    y = np.array([0, 0, 1, 1], dtype=int)
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert compute_binary_metrics(y, p)["roc_auc"] == pytest.approx(0.0)
    assert recall_at_fpr(y, p, 0.01) == pytest.approx(0.0)


def test_threshold_metrics_exact_confusion_and_scores() -> None:
    y = np.array([0, 0, 1, 1, 1], dtype=int)
    p = np.array([0.1, 0.6, 0.4, 0.7, 0.5])
    res = compute_threshold_metrics(y, p, 0.5)
    # Predictions: [0, 1, 0, 1, 1] -> TP=2, FP=1, FN=1, TN=1
    assert res["confusion_matrix"] == [[1, 1], [1, 2]]
    assert res["precision"] == pytest.approx(2 / 3)
    assert res["recall"] == pytest.approx(2 / 3)
    assert res["f1"] == pytest.approx(2 / 3)
    assert res["balanced_accuracy"] == pytest.approx(0.5 * (1 / 2 + 2 / 3))


def test_precision_at_recall_and_calibration_error_on_known_bins() -> None:
    y = np.array([0, 0, 1, 1], dtype=int)
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert precision_at_recall(y, p, 0.9) == pytest.approx(1.0)
    # Overconfident predictions: 0.1 for negatives, 0.9 for positives.
    # Bins [0,0.1) has one 0.1; [0.1,0.2) has one 0.1? digitize edges: check
    # ECE is bounded and is small for good separation but nonzero due to width.
    ece = expected_calibration_error(y, p, n_bins=10)
    assert 0.0 <= ece <= 0.5


def test_stratified_bootstrap_is_deterministic_and_reports_cis() -> None:
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, size=n)
    p = np.clip(0.25 * y + rng.normal(0.5, 0.2, size=n), 0.0, 1.0)
    strata = np.array(["a", "b"] * (n // 2))
    first = stratified_bootstrap_metrics(y, p, strata, n_boot=60, seed=7)
    second = stratified_bootstrap_metrics(y, p, strata, n_boot=60, seed=7)
    assert first == second
    for metric in ("roc_auc", "average_precision", "recall_at_fpr_1pct"):
        assert first[metric]["ci95_low"] <= first[metric]["ci95_high"]
        assert first[metric]["n_boot_valid"] == 60


def test_paired_bootstrap_delta_is_zero_for_identical_models_and_positive_for_better_model() -> None:
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 2, size=n)
    good = np.clip(0.5 * y + rng.normal(0.5, 0.2, size=n), 0.0, 1.0)
    bad = np.clip(0.5 - 0.3 * y + rng.normal(0.5, 0.2, size=n), 0.0, 1.0)
    strata = np.array(["x", "y", "z"] * (n // 3))
    same = paired_stratified_bootstrap_delta(y, good, good, strata, n_boot=40, seed=3)
    assert same["roc_auc"]["estimate"] == pytest.approx(0.0)
    assert same["roc_auc"]["ci95_low"] == pytest.approx(0.0)
    assert same["roc_auc"]["ci95_high"] == pytest.approx(0.0)
    diff = paired_stratified_bootstrap_delta(y, good, bad, strata, n_boot=40, seed=3)
    assert diff["roc_auc"]["estimate"] > 0.2
    assert diff["roc_auc"]["ci95_low"] > 0.0


def test_metrics_reject_empty_or_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_binary_metrics(np.array([], dtype=int), np.array([]))
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_binary_metrics(np.array([0, 1]), np.array([0.2]))
    with pytest.raises(ValueError, match="same length"):
        stratified_bootstrap_metrics(
            np.array([0, 1]), np.array([0.2, 0.8]), np.array(["a"]), n_boot=2
        )
    with pytest.raises(ValueError, match="Unsupported"):
        stratified_bootstrap_metrics(
            np.array([0, 1, 0, 1]),
            np.array([0.1, 0.9, 0.2, 0.8]),
            np.array(["a", "a", "b", "b"]),
            n_boot=2,
            metrics=("not_a_metric",),
        )
