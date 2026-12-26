"""Unit tests for scripts/audit_benchmark_freeze.py (synthetic fixtures, no repo data)."""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from audit_benchmark_freeze import (
    _expected_prediction_split,
    near_duplicate_cross_split_summary,
    numeric_id_pairing_summary,
    parse_object_id_parts,
    scan_h5_exact_hashes,
    split_invariant_summary,
    summarize_exact_hashes,
    validate_prediction_frame,
)


def test_parse_object_id_parts_valid_and_malformed() -> None:
    assert parse_object_id_parts("D2_N02000001") == {
        "pipeline_code": "D2",
        "class_code": "N",
        "numeric_id": 2000001,
    }
    with pytest.raises(ValueError):
        parse_object_id_parts("D3_L00000001")


def _manifest_fixture() -> pd.DataFrame:
    ids = [
        "D1_L00000001",
        "D1_N00000001",
        "D1_L00000002",
        "D1_N00000002",
        "D2_L02000001",
        "D2_N02000001",
        "D2_L02000002",
        "D2_N02000002",
    ]
    return pd.DataFrame(
        {
            "object_id": ids,
            "pipeline_code": [i.split("_")[0] for i in ids],
            "class_code": [i.split("_")[1][0] for i in ids],
            "target": [1, 0, 1, 0, 1, 0, 1, 0],
            "n_bands": [5] * 8,
            "band_mask": [31] * 8,
            "missing_bands": [""] * 8,
            "is_complete_5band": [True] * 8,
            "leakage_group_id": ids,
        }
    )


def test_numeric_id_pairing_summary_singletons() -> None:
    manifest = _manifest_fixture().drop(index=3)  # D1_N00000002 -> singleton L group
    summary = numeric_id_pairing_summary(manifest)
    assert summary["n_objects"] == 7
    assert summary["n_pipeline_numeric_groups"] == 4
    assert summary["n_groups_with_both_L_and_N"] == 3
    assert summary["n_singleton_groups"] == 1
    assert summary["singleton_group_examples"] == ["D1_2"]
    assert summary["all_groups_have_one_L_and_one_N"] is False


def _transfer_split_fixture() -> tuple[dict, dict]:
    mixed = {
        "description": "mixed",
        "train": ["D1_L00000001", "D1_N00000001", "D2_L02000001", "D2_N02000001"],
        "val": ["D1_L00000002", "D2_L02000002"],
        "test": ["D1_N00000002", "D2_N02000002"],
    }
    d1_to_d2 = {
        "description": "transfer",
        "train": ["D1_L00000001", "D1_N00000001"],
        "val": ["D1_L00000002"],
        "test": ["D2_N02000002"],
    }
    d2_to_d1 = {
        "description": "transfer",
        "train": ["D2_L02000001", "D2_N02000001"],
        "val": ["D2_L02000002"],
        "test": ["D1_N00000002"],
    }
    complete = {"seed": 42, "settings": {"MIXED": mixed, "D1_TO_D2": d1_to_d2, "D2_TO_D1": d2_to_d1}}
    all_df = {
        "seed": 42,
        "settings": {
            "ALL_MIXED": mixed,
            "ALL_D1_TO_D2": d1_to_d2,
            "ALL_D2_TO_D1": d2_to_d1,
        },
    }
    return complete, all_df


def test_split_invariant_summary_validates_transfer_slices_and_detects_mutation() -> None:
    manifest = _manifest_fixture()
    complete, all_df = _transfer_split_fixture()
    summary = split_invariant_summary(manifest, complete, all_df)
    for key in (
        "complete::MIXED",
        "complete::D1_TO_D2",
        "complete::D2_TO_D1",
        "all::ALL_MIXED",
        "all::ALL_D1_TO_D2",
        "all::ALL_D2_TO_D1",
    ):
        stats = summary["settings"][key]
        assert stats["intersections"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        assert stats["outside_expected_set"] == 0
        assert stats["missing_from_expected_set"] == 0
        assert stats.get("unexpected_in_expected_partitions", 0) == 0
        assert stats["source_target_pipeline_valid"] is True
        assert stats["partition_matches_mixed"] is True
        assert stats["total_in_parts"] == stats["union_size"]
    assert all(
        entry["complete_subset_of_all"]
        for setting in summary["complete_subset_of_all"].values()
        for entry in setting.values()
    )
    # D1_TO_D2 test must be the target-D2 test slice; a source-D1 held-out ID is invalid.
    mutated_complete, mutated_all = _transfer_split_fixture()
    broken = mutated_complete["settings"]["D1_TO_D2"]
    broken["test"] = ["D1_N00000002"]
    mutated_all["settings"]["ALL_D1_TO_D2"]["test"] = ["D1_N00000002"]
    mutated = split_invariant_summary(manifest, mutated_complete, mutated_all)
    stats = mutated["settings"]["complete::D1_TO_D2"]
    assert stats["source_target_pipeline_valid"] is False
    assert stats["partition_matches_mixed"] is False
    assert stats["missing_from_expected_set"] == 1
    assert stats["unexpected_in_expected_partitions"] == 1


def test_near_duplicate_cross_split_summary_counts() -> None:
    duplicate_groups = pd.DataFrame(
        {
            "object_id": ["a", "b", "c", "d"],
            "leakage_group_id": ["g1", "g1", "g2", "g2"],
        }
    )
    id_to_split = {"a": "train", "b": "test", "c": "train", "d": "train"}
    summary = near_duplicate_cross_split_summary(duplicate_groups, id_to_split)
    assert summary == {
        "objects_in_duplicate_groups_in_split": 4,
        "groups_in_split": 2,
        "cross_split_groups": 1,
        "objects_in_cross_split_groups": 2,
        "test_objects_in_cross_split_groups": 1,
        "test_objects_in_cross_split_fraction": 1.0,
    }


def _prediction_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "object_id": ["D1_L00000001", "D2_N02000001"],
            "pipeline_code": ["D1", "D2"],
            "class_code": ["L", "N"],
            "label": [1, 0],
            "prob": [0.8, 0.2],
            "pred_val_th": [1, 0],
        }
    )
    manifest = _manifest_fixture().set_index("object_id")[
        ["pipeline_code", "class_code", "target", "band_mask", "is_complete_5band", "n_bands"]
    ]
    expected = manifest.reindex(frame["object_id"])
    return frame, expected


def test_validate_prediction_frame_valid_and_invalid_cases() -> None:
    frame, expected = _prediction_fixture()
    ok = validate_prediction_frame(frame, frame["object_id"], expected)
    assert ok["valid"] is True
    assert ok["issues"] == []
    assert ok["threshold_ok"] is True

    bad_label = frame.copy()
    bad_label.loc[0, "label"] = 0
    result = validate_prediction_frame(bad_label, frame["object_id"], expected)
    assert result["valid"] is False
    assert "metadata mismatch in label" in result["issues"]

    bad_threshold = frame.copy()
    bad_threshold["pred_val_th"] = [0, 1]
    result = validate_prediction_frame(bad_threshold, frame["object_id"], expected)
    assert result["valid"] is False
    assert result["threshold_ok"] is False

    missing_score = frame.drop(columns=["prob"])
    result = validate_prediction_frame(missing_score, frame["object_id"], expected)
    assert result["valid"] is False
    assert any("no score/probability column" in issue for issue in result["issues"])

    out_of_range = frame.copy()
    out_of_range.loc[0, "prob"] = 1.2
    result = validate_prediction_frame(out_of_range, frame["object_id"], expected)
    assert result["valid"] is False
    assert result["score_range_ok"] is False


def test_scan_h5_exact_hashes_and_cross_split_summary(tmp_path) -> None:
    h5_path = tmp_path / "images.h5"
    images = np.zeros((3, 5, 4, 4), dtype=np.float32)
    # Object 0 and object 2 are exact all-band duplicates.
    images[2] = images[0]
    # Object 1 shares the g-band pixels with object 0 but differs in other bands.
    images[1, 0] = images[0, 0]
    images[1, 1:] = 1.0
    ids = ["D1_L00000001", "D1_L00000002", "D1_N00000001"]
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("images", data=images)
        handle.create_dataset("object_id", data=np.array(ids, dtype=object), dtype=h5py.string_dtype())
    hash_df, meta = scan_h5_exact_hashes(h5_path, chunk_rows=2)
    assert meta["n_objects"] == 3
    assert meta["nonfinite_values"] == 0
    assert list(hash_df["object_id"]) == ids
    settings = {
        "MIXED": {
            "train": ["D1_L00000001"],
            "val": ["D1_L00000002"],
            "test": ["D1_N00000001"],
        }
    }
    summary = summarize_exact_hashes(hash_df, settings)
    assert summary["all_band_duplicate_groups"] == 1
    assert summary["all_band_objects_in_duplicate_groups"] == 2
    assert summary["any_band_duplicate_objects"] == 3
    mixed = summary["cross_split_by_setting"]["MIXED"]
    assert mixed["all_band_exact_cross_split_groups"] == 1
    assert mixed["all_band_exact_cross_split_test_objects"] == 1
    # Object 1 does not share numeric ID with 0/2, so numeric-ID same-ID byte sharing is 1.
    assert summary["same_numeric_id_pairs_sharing_all_band_bytes"] == 1
    assert summary["same_numeric_id_pairs_sharing_any_band_bytes"] == 1


def test_expected_prediction_split_paths() -> None:
    splits_complete = {"settings": {"MIXED": {"train": [], "val": [], "test": ["t1"]}}}
    splits_all = {"settings": {"ALL_MIXED": {"train": [], "val": [], "test": ["t2"]}}}
    assert _expected_prediction_split(
        "experiments/lens_v4/MIXED/lens_v4_83/seed_42/test_predictions.parquet",
        splits_complete,
        splits_all,
    ) == ("MIXED", "test", ["t1"])
    assert _expected_prediction_split(
        "experiments/cnn_v3/baseline/MIXED/seed_42/test_predictions.parquet",
        splits_complete,
        splits_all,
    ) == ("MIXED", "test", ["t1"])
    assert _expected_prediction_split(
        "experiments/lens_v4_incomplete/ALL_MIXED/combined_masked/seed_42/test_predictions.parquet",
        splits_complete,
        splits_all,
    ) == ("ALL_MIXED", "test", ["t2"])
    assert _expected_prediction_split(
        "reports/lens_physics_v3/cnn_tta/seed_42/predictions_MIXED.parquet",
        splits_complete,
        splits_all,
    ) == ("MIXED", "test", ["t1"])
    assert _expected_prediction_split(
        "reports/lens_physics_v3/svm/predictions/MIXED/linear_svm.parquet",
        splits_complete,
        splits_all,
    ) == ("MIXED", "test", ["t1"])
    assert _expected_prediction_split("experiments/unknown/foo.parquet", splits_complete, splits_all) is None
