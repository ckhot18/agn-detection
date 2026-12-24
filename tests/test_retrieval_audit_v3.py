"""Tests for retrieval metrics and the saved-prediction failure audit helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_evaluation import (
    paired_stratified_bootstrap_delta,
    precision_at_prevalence,
    retrieval_metrics_summary,
    threshold_transfer_metrics,
    top_k_budget_metrics,
)
from scripts.retrieval_failure_audit_v3 import _bin_binned_feature, _make_rgb


def test_top_k_budget_metrics_exact_hand_computed_values() -> None:
    # Descending scores: top 20% = 2 objects = 1 lens + 1 non-lens.
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)
    p = np.array([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
    out = top_k_budget_metrics(y, p, 0.2)
    assert out["n_flagged"] == 2
    assert out["precision"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(0.5)  # 1 of 2 lenses found
    assert out["false_positive_rate"] == pytest.approx(1 / 8)
    assert out["enrichment"] == pytest.approx(0.5 / 0.2)
    assert out["candidates_per_true_lens"] == pytest.approx(2.0)


def test_top_k_budget_metrics_full_budget_and_validation() -> None:
    y = np.array([0, 1, 1, 0], dtype=int)
    p = np.array([0.1, 0.9, 0.8, 0.2])
    full = top_k_budget_metrics(y, p, 1.0)
    assert full["n_flagged"] == 4
    assert full["precision"] == pytest.approx(0.5)
    assert full["recall"] == pytest.approx(1.0)
    assert full["false_positive_rate"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        top_k_budget_metrics(y, p, 0.0)
    with pytest.raises(ValueError):
        top_k_budget_metrics(y, p, 1.5)


def test_precision_at_prevalence_monotone_in_prevalence() -> None:
    values = [precision_at_prevalence(0.8, 0.02, pi) for pi in (0.01, 0.05, 0.5, 0.99)]
    assert values == sorted(values)
    assert values[-1] > 0.99
    with pytest.raises(ValueError):
        precision_at_prevalence(0.8, 0.02, 1.0)


def test_retrieval_metrics_summary_contains_budget_and_fpr_keys() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=400)
    p = np.clip(0.4 * y + rng.normal(0.5, 0.25, size=400), 0.0, 1.0)
    metrics = retrieval_metrics_summary(y, p, fpr_targets=(0.001, 0.01), flag_rates=(0.01, 0.05))
    for key in (
        "roc_auc",
        "average_precision",
        "recall_at_fpr_0p1pct",
        "recall_at_fpr_1pct",
        "precision_at_top_1pct",
        "recall_at_top_5pct",
        "candidates_per_lens_top_1pct",
        "enrichment_at_top_5pct",
    ):
        assert key in metrics
    bm = top_k_budget_metrics(y, p, 0.01)
    assert metrics["precision_at_top_1pct"] == pytest.approx(bm["precision"])


def test_threshold_transfer_metrics_hand_computed() -> None:
    y = np.array([1, 1, 0, 0, 0], dtype=int)
    p = np.array([0.9, 0.2, 0.7, 0.1, 0.05])
    out = threshold_transfer_metrics(y, p, 0.5)
    # pred = [1, 0, 1, 0, 0] -> TP=1, FP=1, FN=1, TN=2
    assert out["n_flagged"] == 2
    assert out["flag_rate"] == pytest.approx(0.4)
    assert out["recall"] == pytest.approx(0.5)
    assert out["false_positive_rate"] == pytest.approx(1 / 3)
    assert out["precision"] == pytest.approx(0.5)
    assert out["balanced_accuracy"] == pytest.approx(0.5 * (0.5 + 2 / 3))


def test_paired_bootstrap_supports_top_budget_metric() -> None:
    rng = np.random.default_rng(5)
    n = 400
    y = rng.integers(0, 2, size=n)
    good = np.clip(0.9 * y + rng.normal(0.05, 0.05, size=n), 0.0, 1.0)
    bad = np.clip(0.1 * y + rng.normal(0.5, 0.1, size=n), 0.0, 1.0)
    strata = np.array(["a", "b", "c", "d"] * (n // 4))
    out = paired_stratified_bootstrap_delta(
        y,
        good,
        bad,
        strata,
        n_boot=40,
        seed=11,
        metrics=("precision_at_top_5pct", "recall_at_fpr_1pct"),
    )
    assert out["precision_at_top_5pct"]["estimate"] == pytest.approx(
        top_k_budget_metrics(y, good, 0.05)["precision"]
        - top_k_budget_metrics(y, bad, 0.05)["precision"]
    )
    assert out["precision_at_top_5pct"]["n_boot_valid"] > 0
    assert out["precision_at_top_5pct"]["fraction_positive"] > 0.5


def test_binned_peak_count_and_no_pair_bins() -> None:
    frame = pd.DataFrame(
        {
            "peak_count": [0.0, 1.0, 2.0, 3.0, 7.0],
            "peak_pair_sed_corr": [0.0, 0.0, 0.9, 0.2, -0.5],
            "peak_pair_distance": [0.0, 0.0, 5.0, 12.0, 2.0],
            "peak2_to_peak1_snr": [0.0, 0.0, 0.6, 0.1, 0.9],
            "peak_pair_logratio_std": [0.0, 0.0, 0.3, 0.9, 0.1],
            "peak_pair_logratio_mean_abs": [0.0, 0.0, 0.4, 1.2, 0.1],
        }
    )
    counts = _bin_binned_feature(frame, "peak_count").tolist()
    assert counts == ["0 peaks", "1 peak", "2 peaks", "3+ peaks", "3+ peaks"]
    sed = _bin_binned_feature(frame, "peak_pair_sed_corr").tolist()
    assert sed[0] == "no pair (peak_count<2)"
    assert sed[1] == "no pair (peak_count<2)"
    assert sed[2] == ">=0.8"
    assert sed[3] == "0.0-0.5"
    assert sed[4] == "<0.0"


def test_make_rgb_returns_unit_range_rgb_for_synthetic_cube() -> None:
    cube = np.random.default_rng(0).normal(1.0, 0.1, size=(5, 41, 41))
    cube[:, 18:23, 18:23] += 5.0
    rgb = _make_rgb(cube)
    assert rgb.shape == (41, 41, 3)
    assert rgb.min() >= 0.0
    assert rgb.max() <= 1.0
    # Red channel is built from the i band (index 2), which has the bright core.
    assert rgb[20, 20, 0] > 0.5
