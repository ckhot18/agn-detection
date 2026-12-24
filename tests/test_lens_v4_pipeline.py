"""Tests for v4 feature-set specifications, materialization, and run summaries."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_features_v4 import (
    MULTIBAND_REQUIRED_NAMES,
    V4_FEATURE_GROUPS,
    V4_FEATURE_NAMES,
)
from lensed_agn.lens_v4_datasets import (
    V4_ABLATION_FEATURE_SETS,
    V4_MAIN_FEATURE_SETS,
    V4_REFERENCE_FEATURE_SETS,
    build_v4_feature_specs,
    load_v4_all_object_tables,
    materialize_v4_all_split,
    materialize_v4_split_matrices,
)
from scripts.train_lens_v4_features import (
    _paired_seed_deltas,
    _retrieval_row,
    _summarize_runs,
)
from scripts.train_lens_v4_incomplete import (
    evaluate_subset,
    fit_training_medians,
    impute_with_medians,
    summarize_seeds,
)
from scripts.ensemble_reliability_v4 import (
    agreement_weights,
    build_feature_candidates,
    fuse_rank_scores,
    load_feature_split_ranks,
    optimize_simplex_auc,
    rank_normalize,
    reliability_cnn_weight,
    validation_table,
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


def test_load_v4_all_object_tables_and_materialize_split(tmp_path) -> None:
    rng = np.random.default_rng(1)
    n_complete, n_incomplete = 4, 3
    complete = pd.DataFrame(
        {
            "object_id": [f"C{i}" for i in range(n_complete)],
            "pipeline_code": ["D1", "D1", "D2", "D2"],
            "class_code": ["L", "N", "L", "N"],
            "label": [1, 0, 1, 0],
            **{
                name: rng.normal(size=n_complete)
                for name in V4_FEATURE_NAMES
            },
        }
    )
    incomplete = pd.DataFrame(
        {
            "object_id": [f"I{i}" for i in range(n_incomplete)],
            "pipeline_code": ["D1", "D1", "D2"],
            "class_code": ["L", "N", "L"],
            "label": [1, 0, 1],
            "n_bands": [4, 3, 2],
            "band_mask": [29, 7, 3],
            **{name: rng.normal(size=n_incomplete) for name in V4_FEATURE_NAMES},
        }
    )
    for name in sorted(MULTIBAND_REQUIRED_NAMES)[:2]:
        incomplete[name] = np.nan
    manifest = pd.DataFrame(
        {
            "object_id": list(complete["object_id"]) + list(incomplete["object_id"]),
            "target": list(complete["label"]) + list(incomplete["label"]),
            "pipeline_code": list(complete["pipeline_code"])
            + list(incomplete["pipeline_code"]),
            "class_code": list(complete["class_code"]) + list(incomplete["class_code"]),
            "is_complete_5band": [True] * n_complete + [False] * n_incomplete,
            "n_bands": [5] * n_complete + list(incomplete["n_bands"]),
            "band_mask": [31] * n_complete + list(incomplete["band_mask"]),
        }
    )
    split_cfg = {
        "train": ["C0", "C1", "I0", "I1"],
        "val": ["C2", "I2"],
        "test": ["C3"],
    }
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"settings": {"ALL_MIXED": split_cfg}}), encoding="utf-8"
    )
    complete_path = tmp_path / "complete.parquet"
    incomplete_path = tmp_path / "incomplete.parquet"
    manifest_path = tmp_path / "manifest.parquet"
    complete.to_parquet(complete_path, index=False)
    incomplete.to_parquet(incomplete_path, index=False)
    manifest.to_parquet(manifest_path, index=False)

    meta, matrix, splits = load_v4_all_object_tables(
        complete_path, incomplete_path, manifest_path, splits_path
    )
    assert len(meta) == 7
    assert matrix.shape == (7, len(V4_FEATURE_NAMES))
    assert meta["is_complete_5band"].tolist() == [True] * 4 + [False] * 3
    assert np.isfinite(matrix[:4]).all()
    assert np.isnan(matrix[4:]).any()
    assert splits["settings"]["ALL_MIXED"]["test"] == ["C3"]

    matrices, meta_parts = materialize_v4_all_split(meta, matrix, split_cfg)
    assert matrices["train"].shape == (4, len(V4_FEATURE_NAMES))
    assert meta_parts["train"]["is_complete_5band"].tolist() == [True, True, False, False]
    assert meta_parts["val"]["n_bands"].tolist() == [5, 2]
    assert meta_parts["test"]["strata"].tolist() == ["D2_N"]

    # Metadata disagreement must be rejected.
    bad = manifest.copy()
    bad.loc[0, "target"] = 0
    bad.to_parquet(manifest_path, index=False)
    with pytest.raises(ValueError, match="label disagrees"):
        load_v4_all_object_tables(
            complete_path, incomplete_path, manifest_path, splits_path
        )


def test_medians_evaluation_and_seed_summary() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    medians = fit_training_medians(X)
    assert medians.tolist() == [3.0, 4.0]
    imputed = impute_with_medians(np.array([[np.nan, 1.0], [2.0, np.nan]]), medians)
    assert np.isfinite(imputed).all()
    assert imputed.tolist() == [[3.0, 1.0], [2.0, 4.0]]
    with pytest.raises(ValueError, match="Feature dimension"):
        impute_with_medians(np.zeros((2, 3)), medians)

    rng = np.random.default_rng(2)
    y = np.array([1, 0] * 20)
    prob = np.clip(0.7 * y + rng.normal(0.1, 0.2, 40), 0.0, 1.0)
    metrics = evaluate_subset(y, prob, 0.4)
    assert metrics["n_objects"] == 40
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["recall_at_fpr_1pct"] <= 1.0
    assert 0.0 <= metrics["precision_at_top_1pct"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy_val_th"] <= 1.0

    rows = []
    for seed, auc in ((42, 0.80), (101, 0.82)):
        rows.append(
            {
                "setting": "ALL_MIXED",
                "variant": "combined_masked",
                "seed": seed,
                "eval_subset": "all",
                "n_objects": 40,
                "roc_auc": auc,
                "recall_at_fpr_1pct": 0.5,
                "precision_at_top_1pct": 1.0,
                "balanced_accuracy_val_th": 0.75,
                "fit_seconds": 1.0,
            }
        )
    summary = summarize_seeds(pd.DataFrame(rows))
    assert len(summary) == 1
    assert summary.iloc[0]["roc_auc_mean"] == pytest.approx(0.81)
    assert summary.iloc[0]["roc_auc_sd"] == pytest.approx(0.0141421, rel=1e-4)
    assert "fit_seconds_mean" not in summary.columns


def test_rank_fusion_and_gate_helpers() -> None:
    ranks = rank_normalize(np.array([0.2, 0.9, 0.5, 0.1]))
    assert ranks.min() == 0.0 and ranks.max() == 1.0
    assert ranks[1] == 1.0 and ranks[3] == 0.0
    with pytest.raises(ValueError, match="finite"):
        rank_normalize(np.array([0.1, np.nan]))
    with pytest.raises(ValueError, match="non-empty"):
        rank_normalize(np.array([]))

    ag = agreement_weights(np.array([0.0, 1.0, 0.8]), np.array([0.0, 0.2, 0.8]))
    assert ag.tolist() == pytest.approx([1.0, 0.2, 1.0])
    with pytest.raises(ValueError, match="shape"):
        agreement_weights(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="Ranks"):
        agreement_weights(np.array([1.2]), np.array([0.5]))

    w = reliability_cnn_weight(np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0]))
    assert w.tolist() == pytest.approx([0.5, 0.5, 0.25])
    with pytest.raises(ValueError, match="non-negative"):
        reliability_cnn_weight(np.array([-1.0]), np.array([1.0]))

    cnn = np.array([0.1, 0.9])
    feat = np.array([0.9, 0.1])
    fused = fuse_rank_scores(cnn, feat, np.array([1.0, 3.0]), np.array([1.0, 1.0]))
    assert set(fused) == {"fixed_0.5", "agreement_weighted", "reliability_weighted"}
    assert fused["fixed_0.5"][0].tolist() == pytest.approx([0.5, 0.5])
    assert fused["reliability_weighted"][0].tolist() == pytest.approx([0.5, 0.3])
    assert fused["reliability_weighted"][1] == pytest.approx(0.375)
    with pytest.raises(ValueError, match="aligned"):
        fuse_rank_scores(cnn, feat, np.ones(3), np.ones(2))


def test_feature_candidates_source_selection_and_fusion() -> None:
    rng = np.random.default_rng(4)
    n = 120
    y = np.array([1, 0] * (n // 2))
    labels = np.array(
        ["e1_56", "lens_115", "lens_physics_core", "lens_v4_83", "lens_v3_v4_198", "lens_v4_physics_core"]
    )
    # Feature 1 (lens_115) is strongly informative; all others are noise.
    ranks = rng.uniform(0, 1, size=(n, len(labels), 3))
    signal = 0.25 * y[:, None] + rng.normal(0.0, 0.05, size=(n, 3))
    ranks[:, 1, :] = np.clip(signal, 0.0, 1.0)
    w, auc = optimize_simplex_auc(ranks.mean(axis=2), y)
    assert len(w) == len(labels) and auc > 0.9
    assert w.sum() == pytest.approx(1.0)
    assert w[1] > 0.5

    candidates = build_feature_candidates(ranks, tuple(labels), y_for_fit=y)
    assert "single_lens_115" in candidates
    assert "equal_all6" in candidates
    assert "val_optimized_all6" in candidates
    for cand in candidates.values():
        assert cand["score"].shape == (n,)
        assert cand["var"].shape == (n,)
        assert cand["var"].min() >= 0.0

    # Candidate variances are actual cross-seed variances of the blend.
    single = build_feature_candidates(ranks, tuple(labels))["single_lens_115"]
    assert np.allclose(single["var"], ranks[:, 1, :].var(axis=1, ddof=0))

    meta = pd.DataFrame(
        {
            "object_id": [f"o{i}" for i in range(n)],
            "pipeline_code": ["D1"] * (n // 2) + ["D2"] * (n // 2),
            "class_code": np.where(y == 1, "L", "N"),
            "label": y,
        }
    )
    table, selected = validation_table("MIXED", meta, candidates)
    assert selected == "single_lens_115"
    assert table["selected"].sum() == 1
    row = table[table["selected"]].iloc[0]
    assert row["val_roc_auc_D1"] > 0.8 and row["val_roc_auc_D2"] > 0.8
    assert row["val_worst_pipeline_auc"] == min(
        row["val_roc_auc_D1"], row["val_roc_auc_D2"]
    )

    # Validation selection must not depend on target test labels: ranks and
    # validation metadata contain no test information at all.
    perm = rng.permutation(n)
    candidates_perm = build_feature_candidates(
        ranks[perm], tuple(labels), y_for_fit=y[perm]
    )
    _, selected_perm = validation_table("MIXED", meta.iloc[perm], candidates_perm)
    assert selected_perm == selected

    # No source label fit means no validation-weighted candidate is added.
    no_fit = build_feature_candidates(ranks, tuple(labels), y_for_fit=None)
    assert "val_optimized_all6" not in no_fit


def test_load_feature_split_ranks_alignment(tmp_path) -> None:
    meta = pd.DataFrame(
        {
            "object_id": ["b", "a", "c"],
            "pipeline_code": ["D1", "D2", "D1"],
            "class_code": ["L", "N", "L"],
            "label": [1, 0, 1],
        }
    )
    sets = ("lens_115", "lens_v4_83")
    for set_name in sets:
        for seed in (42, 101):
            for split in ("val", "test"):
                frame = meta.copy()
                frame["prob"] = np.array([0.9, 0.1, 0.5]) + 0.01 * seed
                if seed == 101:
                    # Reordered rows must still align by object_id.
                    frame = frame.iloc[[2, 0, 1]].reset_index(drop=True)
                run_dir = tmp_path / "MIXED" / set_name / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(run_dir / f"{split}_predictions.parquet", index=False)
    ref, ranks, paths = load_feature_split_ranks(
        tmp_path, "MIXED", sets, (42, 101), "test"
    )
    assert ref["object_id"].tolist() == ["b", "a", "c"]
    assert ranks.shape == (3, 2, 2)
    assert len(paths) == 4
    assert ranks[:, :, 0].max() == 1.0 and ranks[:, :, 0].min() == 0.0
    # Object 'a' (label 0) has lowest prob and must have lowest rank for both seeds/sets.
    a_idx = ref.index[ref["object_id"] == "a"][0]
    assert np.all(ranks[a_idx, :, :] == 0.0)

    bad_path = tmp_path / "MIXED" / "lens_115" / "seed_101" / "test_predictions.parquet"
    bad = pd.read_parquet(bad_path)
    bad.loc[bad["object_id"] == "a", "label"] = 1
    bad.to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="Label disagreement"):
        load_feature_split_ranks(tmp_path, "MIXED", sets, (42, 101), "test")


def test_parallel_bootstrap_jobs_match_direct_metrics() -> None:
    from scripts.ensemble_reliability_v4 import (
        PAIRED_METRICS as ENSEMBLE_METRICS,
    )
    from scripts.ensemble_reliability_v4 import _bootstrap_job as ensemble_job
    from scripts.train_lens_v4_incomplete import (
        BOOTSTRAP_METRICS as INCOMPLETE_METRICS,
    )
    from scripts.train_lens_v4_incomplete import _bootstrap_job as incomplete_job
    from lensed_agn.lens_evaluation import paired_stratified_bootstrap_delta

    rng = np.random.default_rng(11)
    y = np.array([0, 1] * 30, dtype=int)
    score_a = rng.normal(size=60) + 0.6 * y
    score_b = rng.normal(size=60) + 0.2 * y
    strata = np.array(["D1_L", "D1_N", "D2_L", "D2_N"] * 15)

    direct = paired_stratified_bootstrap_delta(
        y, score_a, score_b, strata, n_boot=30, seed=42, metrics=ENSEMBLE_METRICS
    )
    ensemble_rows = ensemble_job(
        {
            "setting": "MIXED",
            "comparison": "a_minus_b",
            "y": y,
            "score_a": score_a,
            "score_b": score_b,
            "strata": strata,
            "n_boot": 30,
        }
    )
    assert len(ensemble_rows) == len(ENSEMBLE_METRICS)
    by_metric = {row["metric"]: row for row in ensemble_rows}
    for metric in ENSEMBLE_METRICS:
        row = by_metric[metric]
        assert row["estimate"] == round(direct[metric]["estimate"], 5)
        assert row["ci95_low"] == round(direct[metric]["ci95_low"], 5)
        assert row["ci95_high"] == round(direct[metric]["ci95_high"], 5)
        assert row["n_boot"] == 30

    direct_inc = paired_stratified_bootstrap_delta(
        y,
        score_a,
        score_b,
        strata,
        n_boot=30,
        seed=42,
        metrics=INCOMPLETE_METRICS,
    )
    incomplete_rows = incomplete_job(
        {
            "setting": "ALL_MIXED",
            "eval_subset": "all",
            "y": y,
            "score_a": score_a,
            "score_b": score_b,
            "strata": strata,
            "n_boot": 30,
        }
    )
    assert len(incomplete_rows) == len(INCOMPLETE_METRICS)
    inc_by_metric = {row["metric"]: row for row in incomplete_rows}
    for metric in INCOMPLETE_METRICS:
        row = inc_by_metric[metric]
        assert row["estimate"] == round(direct_inc[metric]["estimate"], 5)
        assert row["eval_subset"] == "all"
        assert row["comparison"] == "combined_masked_minus_complete_only"
