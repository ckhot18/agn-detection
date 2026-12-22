"""Unit tests for interpretability helpers on raw_v3 lens features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_lens_v3 import (
    group_permutation_importance,
    paired_deltas_vs_cnn,
    reliability_bins,
)


def test_reliability_bins_report_counts_and_gaps() -> None:
    y = np.array([0, 0, 1, 1, 1, 0], dtype=int)
    p = np.array([0.05, 0.15, 0.85, 0.95, 0.9, 0.55], dtype=float)
    bins = reliability_bins(y, p, n_bins=10)
    assert len(bins) == 10
    assert bins["n"].sum() == len(y)
    assert bins.loc[0, "n"] == 1
    assert bins.loc[0, "mean_pred"] == pytest.approx(0.05)
    assert bins.loc[0, "observed_rate"] == pytest.approx(0.0)
    assert bins.loc[9, "observed_rate"] == pytest.approx(1.0)
    assert bins["n"].min() >= 0
    assert bins["calibration_gap"].dropna().abs().max() <= 1.0


def test_reliability_bins_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        reliability_bins(np.array([0, 1]), np.array([0.2]))


class _ColumnModel:
    """Toy probabilistic model reading one feature column only."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        score = np.clip(X[:, 0], -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-score))
        return np.column_stack([1.0 - p, p])


def test_group_permutation_importance_detects_relevant_group() -> None:
    rng = np.random.default_rng(3)
    n = 400
    X = rng.normal(0.0, 1.0, size=(n, 115))
    y = (X[:, 0] + 0.2 * rng.normal(size=n) > 0).astype(int)
    # Set non-relevant feature values to small deterministic noise.
    model = _ColumnModel()
    imp = group_permutation_importance(model, X, y, n_repeats=4, seed=7)
    assert set(imp["group"]) == {
        "background_noise",
        "brightness",
        "shape_morphology",
        "multi_band_relative",
        "multi_peak",
    }
    assert imp["n_features"].sum() == 115
    indexed = imp.set_index("group")
    assert indexed.loc["background_noise", "importance_mean"] > 0.05
    # Irrelevant group columns were not used by the toy model.
    assert indexed.loc["multi_band_relative", "importance_mean"] == pytest.approx(0.0)
    assert (imp["base_roc_auc"] > 0.8).all()


def test_paired_deltas_vs_cnn_aligns_ids_and_reports_positive_gain(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(11)
    n = 120
    labels = np.array([0, 1] * (n // 2), dtype=int)
    object_ids = [f"obj_{i:04d}" for i in range(n)]
    pipeline = np.array(["D1", "D2"] * (n // 2))
    class_code = np.where(labels == 1, "L", "N")
    # Feature model is strongly informative; CNN reference is near random.
    good_prob = np.clip(0.2 + 0.6 * labels + rng.normal(0, 0.03, n), 0.0, 1.0)
    cnn_prob = rng.uniform(0.3, 0.7, n)
    strat_a = str(tmp_path / "cnn_predictions.parquet")
    pd.DataFrame(
        {
            "object_id": object_ids[::-1],  # deliberately shuffled order
            "pipeline_code": pipeline[::-1],
            "class_code": class_code[::-1],
            "label": labels[::-1],
            "prob": cnn_prob[::-1],
            "pred_val_th": (cnn_prob[::-1] >= 0.5).astype(int),
        }
    ).to_parquet(strat_a, index=False)
    pred_dir = tmp_path / "lens_v3"
    for setting in ("MIXED", "D1_TO_D2", "D2_TO_D1"):
        run_dir = pred_dir / setting / "lens_115" / "hist_gb"
        run_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "object_id": object_ids,
                "pipeline_code": pipeline,
                "class_code": class_code,
                "label": labels,
                "prob": good_prob,
                "pred_val_th": (good_prob >= 0.5).astype(int),
            }
        ).to_parquet(run_dir / "test_predictions.parquet", index=False)

    deltas = paired_deltas_vs_cnn(
        pred_dir=pred_dir,
        cnn_templates={key: strat_a for key in ("MIXED", "D1_TO_D2", "D2_TO_D1")},
        feature_sets=("lens_115",),
        n_boot=30,
        seed=7,
    )
    assert len(deltas) == 9  # 3 settings x 3 paired metrics
    auc_rows = deltas[deltas["metric"] == "roc_auc"]
    assert len(auc_rows) == 3
    assert (auc_rows["estimate"] > 0.2).all()
    assert (auc_rows["ci95_low"] > 0).all()
    assert (auc_rows["fraction_positive"] == 1.0).all()
