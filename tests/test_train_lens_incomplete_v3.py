"""Tests for extending physics-informed lens features to incomplete-band objects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_features import LENS_FEATURE_NAMES
from scripts.create_splits_all_v3 import build_all_objects_splits
from scripts.create_splits_v3 import build_splits_v3_dict
from scripts.train_lens_incomplete_v3 import (
    fit_training_medians,
    impute_with_medians,
    load_all_object_tables,
    materialize_all_split,
    plot_incomplete_by_nbands,
    train_and_evaluate_seed,
)


def test_median_imputation_uses_fixed_training_medians_only() -> None:
    X_train = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    medians = fit_training_medians(X_train)
    np.testing.assert_array_equal(medians, [3.0, 20.0])
    X_with_nan = np.array([[np.nan, 7.0], [9.0, np.nan]])
    imputed = impute_with_medians(X_with_nan, medians)
    np.testing.assert_array_equal(imputed, [[3.0, 7.0], [9.0, 20.0]])
    assert np.isfinite(imputed).all()


def test_fit_training_medians_rejects_non_finite_training_rows() -> None:
    with pytest.raises(ValueError, match="fully finite"):
        fit_training_medians(np.array([[1.0, np.nan]]))


def _make_synthetic_tables(
    per_stratum: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object], np.ndarray]:
    """Build manifest, feature tables, base splits, all-object splits, and matrix."""
    rng = np.random.default_rng(11)
    feature_names = list(LENS_FEATURE_NAMES)
    manifest_rows = []
    complete_rows = []
    incomplete_rows = []

    for pipeline in ("D1", "D2"):
        for class_code in ("L", "N"):
            label = int(class_code == "L")
            for is_complete, suffix, count in (
                (True, "C", per_stratum),
                (False, "I", per_stratum),
            ):
                for j in range(count):
                    oid = f"{pipeline}_{class_code}_{suffix}{j:03d}"
                    manifest_rows.append(
                        {
                            "object_id": oid,
                            "pipeline_code": pipeline,
                            "class_code": class_code,
                            "target": label,
                            "is_complete_5band": is_complete,
                            "n_bands": 5 if is_complete else 4,
                            "band_mask": 31 if is_complete else 30,
                        }
                    )
                    values = rng.normal(0.0, 1.0, size=len(feature_names))
                    values[0] += 1.5 * label  # g_background carries a synthetic signal.
                    row = {
                        "object_id": oid,
                        "pipeline_code": pipeline,
                        "class_code": class_code,
                        "label": label,
                    }
                    if is_complete:
                        row.update(dict(zip(feature_names, values)))
                        complete_rows.append(row)
                    else:
                        # Missing g band: all g_* features are NaN, as produced by
                        # the masked extractor, while remaining features stay finite.
                        masked_values = values.copy()
                        for k, name in enumerate(feature_names):
                            if name.startswith("g_"):
                                masked_values[k] = np.nan
                        row.update(
                            {
                                "n_bands": 4,
                                "band_mask": 30,
                                **dict(zip(feature_names, masked_values)),
                            }
                        )
                        incomplete_rows.append(row)

    manifest = pd.DataFrame(manifest_rows)
    complete = pd.DataFrame(complete_rows)
    incomplete = pd.DataFrame(incomplete_rows)
    base = build_splits_v3_dict(manifest, seed=42)
    splits_all = build_all_objects_splits(manifest, base, seed=42)
    matrix = np.vstack(
        [
            complete.loc[:, feature_names].to_numpy(dtype=np.float64),
            incomplete.loc[:, feature_names].to_numpy(dtype=np.float64),
        ]
    )
    return manifest, complete, incomplete, splits_all, matrix


def test_load_and_materialize_all_objects_preserves_missing_band_nan(tmp_path: Path) -> None:
    manifest, complete, incomplete, splits_all, _ = _make_synthetic_tables()
    manifest_path = tmp_path / "manifest.parquet"
    complete_path = tmp_path / "complete.parquet"
    incomplete_path = tmp_path / "incomplete.parquet"
    splits_path = tmp_path / "splits_all.parquet"
    manifest.to_parquet(manifest_path, index=False)
    complete.to_parquet(complete_path, index=False)
    incomplete.to_parquet(incomplete_path, index=False)
    import json

    splits_path.write_text(json.dumps(splits_all), encoding="utf-8")

    meta_df, matrix, splits = load_all_object_tables(
        complete_path, incomplete_path, manifest_path, splits_path
    )
    assert len(meta_df) == len(manifest) == 240
    assert matrix.shape == (240, len(LENS_FEATURE_NAMES))
    assert np.isfinite(matrix[: len(complete)]).all()
    assert np.isnan(matrix[len(complete) :]).any()
    assert not np.isinf(matrix).any()
    assert meta_df["is_complete_5band"].sum() == len(complete)

    # The returned feature matrix must align row-by-row with meta_df.
    complete_indexed = complete.set_index("object_id")
    first_g = float(complete_indexed.loc[meta_df.iloc[0]["object_id"], "g_background"])
    assert matrix[0, 0] == pytest.approx(first_g)

    matrices, parts = materialize_all_split(meta_df, matrix, splits["settings"]["ALL_MIXED"])
    assert matrices["train"].shape[0] == len(parts["train"]["object_id"])
    assert matrices["test"].shape[0] == len(parts["test"]["object_id"])
    assert set(parts["test"]["object_id"]) == set(splits["settings"]["ALL_MIXED"]["test"])
    # Every split row can be traced back to its object-level feature row.
    row_lookup = {oid: i for i, oid in enumerate(meta_df["object_id"])}
    test_rows = np.array([row_lookup[oid] for oid in parts["test"]["object_id"]])
    np.testing.assert_array_equal(matrices["test"], matrix[test_rows])


def test_load_rejects_feature_table_with_mismatched_manifest_label(tmp_path: Path) -> None:
    manifest, complete, incomplete, splits_all, _ = _make_synthetic_tables(per_stratum=10)
    bad_complete = complete.copy()
    bad_complete.loc[0, "label"] = 1 - int(bad_complete.loc[0, "label"])
    manifest_path = tmp_path / "manifest.parquet"
    complete_path = tmp_path / "complete.parquet"
    incomplete_path = tmp_path / "incomplete.parquet"
    splits_path = tmp_path / "splits_all.json"
    import json

    manifest.to_parquet(manifest_path, index=False)
    bad_complete.to_parquet(complete_path, index=False)
    incomplete.to_parquet(incomplete_path, index=False)
    splits_path.write_text(json.dumps(splits_all), encoding="utf-8")
    with pytest.raises(ValueError, match="label disagrees with manifest"):
        load_all_object_tables(complete_path, incomplete_path, manifest_path, splits_path)


def test_incomplete_training_pipeline_runs_end_to_end_on_synthetic_data(tmp_path: Path) -> None:
    manifest, complete, incomplete, splits_all, _ = _make_synthetic_tables(per_stratum=30)
    manifest_path = tmp_path / "manifest.parquet"
    complete_path = tmp_path / "complete.parquet"
    incomplete_path = tmp_path / "incomplete.parquet"
    splits_path = tmp_path / "splits_all.json"
    import json

    manifest.to_parquet(manifest_path, index=False)
    complete.to_parquet(complete_path, index=False)
    incomplete.to_parquet(incomplete_path, index=False)
    splits_path.write_text(json.dumps(splits_all), encoding="utf-8")

    meta_df, matrix, splits = load_all_object_tables(
        complete_path, incomplete_path, manifest_path, splits_path
    )
    matrices, meta_parts = materialize_all_split(meta_df, matrix, splits["settings"]["ALL_MIXED"])
    exp_dir = tmp_path / "exp"
    results, rows, stored = train_and_evaluate_seed(
        matrices, meta_parts, "ALL_MIXED", seed=42, n_boot=3, exp_dir=exp_dir
    )
    assert set(results.keys()) >= {"complete_only", "combined_masked", "paired_deltas"}
    assert len(rows) == 6
    assert set(stored["prob"].keys()) == {"complete_only", "combined_masked"}
    n_test = matrices["test"].shape[0]
    for variant in ("complete_only", "combined_masked"):
        prob = stored["prob"][variant]
        assert prob.shape == (n_test,)
        assert np.isfinite(prob).all() and ((prob >= 0.0) & (prob <= 1.0)).all()
        pred_path = exp_dir / "ALL_MIXED" / variant / "seed_42" / "test_predictions.parquet"
        assert pred_path.is_file()
        pred_df = pd.read_parquet(pred_path)
        assert len(pred_df) == n_test
        assert pred_df["prob"].between(0.0, 1.0).all()
    # Paired-bootstrap deltas cover all, complete-only, and incomplete test subsets.
    assert set(results["paired_deltas"].keys()) == {"all", "complete", "incomplete"}
    for delta_metrics in results["paired_deltas"].values():
        assert set(delta_metrics.keys()) == {"roc_auc", "average_precision", "recall_at_fpr_1pct"}


def test_cross_pipeline_incomplete_evaluation_uses_only_present_test_pipeline(
    tmp_path: Path,
) -> None:
    """ALL_D1_TO_D2 has only D2 in test; its pipeline breakdown must not fail on D1."""
    manifest, complete, incomplete, splits_all, _ = _make_synthetic_tables(per_stratum=15)
    manifest_path = tmp_path / "manifest.parquet"
    complete_path = tmp_path / "complete.parquet"
    incomplete_path = tmp_path / "incomplete.parquet"
    splits_path = tmp_path / "splits_all.json"
    import json

    manifest.to_parquet(manifest_path, index=False)
    complete.to_parquet(complete_path, index=False)
    incomplete.to_parquet(incomplete_path, index=False)
    splits_path.write_text(json.dumps(splits_all), encoding="utf-8")

    meta_df, matrix, splits = load_all_object_tables(
        complete_path, incomplete_path, manifest_path, splits_path
    )
    matrices, meta_parts = materialize_all_split(
        meta_df, matrix, splits["settings"]["ALL_D1_TO_D2"]
    )
    results, rows, _ = train_and_evaluate_seed(
        matrices, meta_parts, "ALL_D1_TO_D2", seed=42, n_boot=2, exp_dir=tmp_path / "exp"
    )
    assert len(rows) == 6
    for variant in ("complete_only", "combined_masked"):
        pipeline_breakdown = results[variant]["test_incomplete_by_pipeline"]
        assert set(pipeline_breakdown.keys()) == {"D2"}
        assert pipeline_breakdown["D2"]["n_objects"] > 0


def test_incomplete_by_nbands_plot_reads_seed_nested_results(tmp_path: Path) -> None:
    """Plot helper must read results[setting][seed_N][variant], matching JSON layout."""
    setting_res = {
        "complete_only": {
            "test_incomplete_by_n_bands": {
                "4": {"roc_auc": 0.9, "n_objects": 50},
                "3": {"roc_auc": 0.8, "n_objects": 25},
            }
        },
        "combined_masked": {
            "test_incomplete_by_n_bands": {
                "4": {"roc_auc": 0.92, "n_objects": 50},
                "3": {"roc_auc": 0.83, "n_objects": 25},
            }
        },
    }
    report = {"results": {"ALL_MIXED": {"seed_42": setting_res}}}
    summary = pd.DataFrame({"seed": [42]})
    plot_incomplete_by_nbands(report, summary, tmp_path)
    assert (tmp_path / "incomplete_by_n_bands.png").is_file()
