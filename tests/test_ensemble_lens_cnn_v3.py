"""Tests for the CNN + physics-informed feature rank-fusion experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.ensemble_lens_cnn_v3 import (
    WEIGHT_GRID,
    blend_ranks,
    evaluate_setting,
    load_aligned_predictions,
    rank_normalize,
)


def test_rank_normalize_is_monotone_bounded_and_handles_ties() -> None:
    """Ranks keep order, stay in (0, 1], and split ties evenly."""
    prob = np.array([0.9, 0.1, 0.5, 0.5])
    ranks = rank_normalize(prob)
    assert np.all(ranks > 0.0) and np.all(ranks <= 1.0)
    assert np.argsort(prob).tolist() == np.argsort(ranks).tolist()
    assert ranks[2] == ranks[3]  # tied scores share their average rank
    assert ranks[1] < ranks[2] < ranks[0]


def test_blend_ranks_endpoints_recover_members_and_midpoint_is_between() -> None:
    """Weight 0/1 returns a member's ranks; 0.5 sits between them."""
    cnn = np.array([0.2, 0.4, 0.6, 0.8])
    lens = np.array([0.8, 0.6, 0.4, 0.2])
    assert np.allclose(blend_ranks(cnn, lens, 0.0), rank_normalize(cnn))
    assert np.allclose(blend_ranks(cnn, lens, 1.0), rank_normalize(lens))
    mid = blend_ranks(cnn, lens, 0.5)
    assert np.allclose(mid, 0.5 * rank_normalize(cnn) + 0.5 * rank_normalize(lens))
    with pytest.raises(ValueError):
        blend_ranks(cnn, lens, 1.5)


def test_load_aligned_predictions_pairs_by_object_id_and_checks_labels(tmp_path) -> None:
    """Rows are aligned by ID regardless of file order; bad labels raise."""
    ids = ["obj_c", "obj_a", "obj_b", "obj_d"]
    cnn = pd.DataFrame(
        {
            "object_id": ids,
            "label": [1, 0, 1, 0],
            "prob": [0.9, 0.1, 0.8, 0.2],
        }
    )
    lens = pd.DataFrame(
        {
            "object_id": ids[::-1],
            "pipeline_code": ["D1", "D1", "D2", "D2"],
            "class_code": ["L", "N", "L", "N"],
            "label": [0, 1, 0, 1],
            "prob": [0.3, 0.7, 0.2, 0.85],
        }
    )
    cnn_path = tmp_path / "cnn.parquet"
    lens_path = tmp_path / "lens.parquet"
    cnn.to_parquet(cnn_path)
    lens.to_parquet(lens_path)

    merged = load_aligned_predictions(cnn_path, lens_path)
    assert len(merged) == len(ids)
    row = merged[merged["object_id"] == "obj_a"].iloc[0]
    assert row["prob_cnn"] == pytest.approx(0.1)
    assert row["prob_lens"] == pytest.approx(0.2)

    lens_bad = lens.copy()
    lens_bad.loc[lens_bad["object_id"] == "obj_a", "label"] = 1
    lens_bad.to_parquet(lens_path)
    with pytest.raises(ValueError, match="Label mismatch"):
        load_aligned_predictions(cnn_path, lens_path)


def test_evaluate_setting_reports_all_arms_and_weight_sweep() -> None:
    """Summary has the three arms, deltas cover AUC, and the sweep is complete."""
    rng = np.random.default_rng(0)
    n = 200
    label = rng.integers(0, 2, size=n)
    frame = pd.DataFrame(
        {
            "object_id": np.arange(n),
            "pipeline_code": np.where(np.arange(n) % 2 == 0, "D1", "D2"),
            "class_code": np.where(label == 1, "L", "N"),
            "label": label,
            "prob_cnn": np.clip(0.5 + 0.3 * label + rng.normal(0, 0.1, n), 0.01, 0.99),
            "prob_lens": np.clip(0.5 + 0.3 * label + rng.normal(0, 0.1, n), 0.01, 0.99),
        }
    )
    summary, deltas, sweep = evaluate_setting("MIXED", frame, n_boot=20, seed=42)
    assert {row["arm"] for row in summary} == {"cnn4", "lens115_histgb", "rank_fusion_w0.5"}
    assert len(sweep) == len(WEIGHT_GRID)
    assert {row["lens_weight"] for row in sweep} == set(WEIGHT_GRID)
    auc_deltas = [d for d in deltas if d["metric"] == "roc_auc"]
    assert {d["comparison"] for d in auc_deltas} == {"fusion_minus_cnn", "fusion_minus_features"}
