"""Tests for the definitive-results assembly."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.assemble_definitive_results_v3 import (
    best_worst_case_weight,
    cnn_and_fusion_table,
    feature_multiseed_table,
    t_confidence_interval,
)


def test_t_confidence_interval_is_symmetric_and_wider_than_sem() -> None:
    """The 95% t-interval is centred on the mean and wider than the SEM."""
    low, high = t_confidence_interval(1.0, 0.1, 5)
    assert low < 1.0 < high
    assert (high - low) / 2 == pytest.approx(2.776 * 0.1 / 5**0.5, rel=1e-3)
    assert low == pytest.approx(2.0 - high)


def test_best_worst_case_weight_picks_balanced_optimum() -> None:
    """The chosen weight maximises the minimum AUC across settings."""
    sweep = pd.DataFrame(
        {
            "lens_weight": [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            "setting": ["D1_TO_D2"] * 3 + ["D2_TO_D1"] * 3,
            "roc_auc": [0.5, 0.7, 0.6, 0.9, 0.8, 0.4],
        }
    )
    weight, worst = best_worst_case_weight(sweep)
    assert weight == 0.5
    assert worst == pytest.approx(0.7)


def test_feature_multiseed_table_reports_t_intervals() -> None:
    """Rows carry mean, SD, and an interval that brackets the mean."""
    frame = pd.DataFrame(
        {
            "setting": ["MIXED", "D1_TO_D2"],
            "feature_set": ["lens_115", "lens_115"],
            "n_seeds": [5, 5],
            "test_roc_auc_mean": [0.98, 0.74],
            "test_roc_auc_sd": [0.001, 0.006],
        }
    )
    table = feature_multiseed_table(frame)
    assert len(table) == 2
    for _, row in table.iterrows():
        assert row["ci95_low"] < row["roc_auc_mean"] < row["ci95_high"]
    assert set(table["uncertainty"]) == {"5-seed t-interval"}


def test_cnn_and_fusion_table_extracts_seed42_cnn() -> None:
    """Only the seed-42 cnn4 rows are used, and fusion CIs come from the CSV."""
    cnn_results = {
        "results": [
            {
                "config_name": "cnn4",
                "setting": "MIXED",
                "seed": 42,
                "test": {
                    "roc_auc": 0.9864,
                    "roc_auc_ci95": {"ci95_low": 0.9851, "ci95_high": 0.9876},
                },
            },
            {
                "config_name": "cnn4",
                "setting": "MIXED",
                "seed": 7,
                "test": {
                    "roc_auc": 0.9,
                    "roc_auc_ci95": {"ci95_low": 0.8, "ci95_high": 0.95},
                },
            },
        ]
    }
    ensemble = pd.DataFrame(
        {
            "setting": ["MIXED"],
            "arm": ["rank_fusion_w0.5"],
            "test_roc_auc": [0.9902],
            "test_roc_auc_ci_low": [0.9891],
            "test_roc_auc_ci_high": [0.9913],
        }
    )
    table = cnn_and_fusion_table(cnn_results, ensemble)
    cnn_row = table[table["model"] == "CNN-4"].iloc[0]
    assert cnn_row["roc_auc_mean"] == pytest.approx(0.9864)
    assert cnn_row["ci95_low"] == pytest.approx(0.9851)
    fusion_row = table[table["model"] == "CNN + physics fusion"].iloc[0]
    assert fusion_row["ci95_high"] == pytest.approx(0.9913)
