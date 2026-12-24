"""Tests for v4 feature-set specifications, materialization, and run summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_features_v4 import V4_FEATURE_GROUPS, V4_FEATURE_NAMES
from lensed_agn.lens_v4_datasets import (
    V4_ABLATION_FEATURE_SETS,
    V4_MAIN_FEATURE_SETS,
    V4_REFERENCE_FEATURE_SETS,
    build_v4_feature_specs,
    materialize_v4_split_matrices,
)
from scripts.train_lens_v4_features import (
    _paired_seed_deltas,
    _retrieval_row,
    _summarize_runs,
)


def test_v4_feature_specs_sizes_and_partition() -> None:
    specs = build_v4_feature_specs()
    assert len(specs["lens_v4_83"]) == len(V4_FEATURE_NAMES)
    assert [name for _, name in specs["lens_v4_83"]] == list(V4_FEATURE_NAMES)
    assert len(specs["lens_v3_v4_198"]) == 115 + 83
    assert len(specs["lens_v4_physics_core"]) == 83 - len(
        V4_FEATURE_GROUPS["detection"]
    )
    assert len(specs["lens_115"]) == 115
    assert len(specs["e1_56"]) == 56
    assert len(specs["lens_physics_core"]) == 90
    # Group-only sets partition the v4 schema; leave-one-out sizes complement.
    group_only_names: list[str] = []
    for group, names in V4_FEATURE_GROUPS.items():
        only = specs[f"v4_only_{group}"]
        assert [n for _, n in only] == list(names)
        group_only_names.extend(n for _, n in only)
        minus = specs[f"v4_minus_{group}"]
        assert len(minus) == len(V4_FEATURE_NAMES) - len(names)
        assert set(n for _, n in minus) == set(V4_FEATURE_NAMES) - set(names)
    assert sorted(group_only_names) == sorted(V4_FEATURE_NAMES)
    for name in V4_ABLATION_FEATURE_SETS:
        assert name in specs
    for name in (*V4_MAIN_FEATURE_SETS, *V4_REFERENCE_FEATURE_SETS):
        assert name in specs


def test_materialize_v4_split_matrices_mixed_and_single_sources() -> None:
    matrices = {
        "e1": np.arange(5 * 2, dtype=float).reshape(5, 2),
        "lens": np.arange(5 * 3, dtype=float).reshape(5, 3) + 100.0,
        "v4": np.arange(5 * 4, dtype=float).reshape(5, 4) + 200.0,
    }
    indices = {
        "e1": {"a": 0, "b": 1},
        "lens": {"x": 0, "y": 1, "z": 2},
        "v4": {"p": 0, "q": 1, "r": 2, "s": 3},
    }
    rows = {
        "train": np.array([4, 1, 0]),
        "val": np.array([2]),
        "test": np.array([3]),
    }
    mixed_mats, mixed_names = materialize_v4_split_matrices(
        [("lens", "x"), ("v4", "q")], matrices, indices, rows
    )
    assert mixed_names == ["lens::x", "v4::q"]
    assert mixed_mats["train"].shape == (3, 2)
    assert mixed_mats["train"][:, 0].tolist() == [112.0, 103.0, 100.0]
    assert mixed_mats["train"][:, 1].tolist() == [217.0, 205.0, 201.0]
    assert mixed_mats["test"].tolist() == [[109.0, 213.0]]

    single_mats, single_names = materialize_v4_split_matrices(
        [("v4", "r"), ("v4", "s")], matrices, indices, rows
    )
    assert single_names == ["r", "s"]
    assert single_mats["val"].tolist() == [[210.0, 211.0]]

    with pytest.raises(ValueError, match="Unknown feature source"):
        materialize_v4_split_matrices([("bogus", "x")], matrices, indices, rows)
    with pytest.raises(ValueError, match="duplicate display names"):
        materialize_v4_split_matrices(
            [("lens", "x"), ("lens", "x")], matrices, indices, rows
        )


def test_retrieval_row_contains_budget_and_transfer_fields() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=300)
    p = np.clip(0.6 * y + rng.normal(0.2, 0.25, size=300), 0.0, 1.0)
    row = _retrieval_row(y, p, y, p, 0.5, 1.25)
    for key in (
        "val_roc_auc",
        "val_f1_threshold",
        "fit_seconds",
        "test_roc_auc",
        "test_average_precision",
        "test_recall_at_fpr_0p1pct",
        "test_recall_at_fpr_1pct",
        "test_precision_at_top_0p1pct",
        "test_precision_at_top_1pct",
        "test_recall_at_top_1pct",
        "test_candidates_per_lens_top_1pct",
        "test_balanced_accuracy_val_th",
        "test_f1_val_th",
    ):
        assert key in row, key
        assert np.isfinite(row[key]), key
    assert row["val_f1_threshold"] == 0.5
    assert row["fit_seconds"] == 1.25


def _synthetic_runs() -> pd.DataFrame:
    rows = []
    for setting in ("MIXED", "D1_TO_D2", "D2_TO_D1"):
        for seed in (42, 101):
            for fset, base in (("lens_115", 0.80), ("lens_v4_83", 0.82)):
                rows.append(
                    {
                        "suite": "main",
                        "setting": setting,
                        "feature_set": fset,
                        "n_features": 100,
                        "seed": seed,
                        "seed_shift": 0.0,
                        "test_roc_auc": base + 0.001 * (seed == 42),
                        "test_average_precision": base,
                        "test_recall_at_fpr_0p1pct": base - 0.2,
                        "test_recall_at_fpr_1pct": base - 0.1,
                        "test_precision_at_top_1pct": 1.0,
                        "test_recall_at_top_1pct": 0.02,
                    }
                )
    return pd.DataFrame(rows)


def test_summarize_runs_and_paired_seed_deltas() -> None:
    df = _synthetic_runs()
    summary = _summarize_runs(df)
    assert len(summary) == 3 * 2
    row = summary[
        (summary["setting"] == "MIXED") & (summary["feature_set"] == "lens_v4_83")
    ].iloc[0]
    assert row["n_seeds"] == 2
    assert row["test_roc_auc_mean"] == pytest.approx(0.8205)
    assert row["test_roc_auc_sd"] == pytest.approx(0.00070710678, rel=1e-3)

    deltas, delta_summary = _paired_seed_deltas(df)
    assert not deltas.empty
    assert len(deltas) == 3 * 2 * 6
    d = delta_summary[
        (delta_summary["candidate"] == "lens_v4_83")
        & (delta_summary["metric"] == "test_roc_auc")
    ]
    assert len(d) == 3
    for _, r in d.iterrows():
        assert r["n_seeds"] == 2
        assert r["fraction_positive"] == 1.0
