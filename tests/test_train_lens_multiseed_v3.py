"""Unit tests for multi-seed physics-feature robustness summaries."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.train_lens_multiseed_v3 import (
    paired_seed_deltas,
    summarize_multiseed,
    summarize_seed_deltas,
)


def _toy_runs() -> pd.DataFrame:
    rows = []
    for seed in (42, 101):
        for feature_set, auc in (("e1_56", 0.90), ("lens_115", 0.92)):
            for setting in ("MIXED", "D1_TO_D2", "D2_TO_D1"):
                bonus = 0.01 if seed == 101 else 0.0
                rows.append(
                    {
                        "setting": setting,
                        "feature_set": feature_set,
                        "seed": seed,
                        "test_roc_auc": auc + bonus,
                        "test_average_precision": auc,
                        "test_recall_at_fpr_1pct": 0.5,
                        "test_precision_at_recall_90pct": 0.7,
                        "test_balanced_accuracy_val_th": 0.8,
                    }
                )
    return pd.DataFrame(rows)


def test_summarize_multiseed_reports_mean_and_sample_sd() -> None:
    summary = summarize_multiseed(_toy_runs())
    assert len(summary) == 6  # 2 sets x 3 settings
    row = summary[
        (summary["setting"] == "MIXED") & (summary["feature_set"] == "e1_56")
    ].iloc[0]
    assert row["n_seeds"] == 2
    assert row["test_roc_auc_mean"] == pytest.approx(0.905)
    assert row["test_roc_auc_sd"] == pytest.approx(0.007071, rel=1e-4)
    assert row["test_roc_auc_min"] == pytest.approx(0.90)
    assert row["test_roc_auc_max"] == pytest.approx(0.91)


def test_paired_seed_deltas_and_summary() -> None:
    deltas = paired_seed_deltas(_toy_runs())
    assert len(deltas) == 6  # 3 settings x 2 seeds
    assert (deltas["delta"] - 0.02).abs().max() < 1e-12
    summary = summarize_seed_deltas(deltas)
    assert len(summary) == 3
    assert (summary["mean_delta"] - 0.02).abs().max() < 1e-12
    assert (summary["fraction_positive"] == 1.0).all()
    assert (summary["n_seeds"] == 2).all()


def test_paired_seed_deltas_rejects_missing_seed_pair() -> None:
    runs = _toy_runs()
    incomplete = runs[~((runs["feature_set"] == "lens_115") & (runs["seed"] == 101))]
    with pytest.raises(ValueError, match="Missing paired run"):
        paired_seed_deltas(incomplete)
