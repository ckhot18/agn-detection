"""Tests for leakage-aware grouping and grouped stratified splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.leakage import (
    assert_group_isolation,
    assign_groups_stratified,
    attach_leakage_groups,
    partition_counts,
)


def _toy_manifest(n_per_stratum: int = 100) -> pd.DataFrame:
    """Balanced manifest with four strata and a few duplicate groups."""
    rows = []
    oid = 0
    for pipeline in ("D1", "D2"):
        for class_code in ("L", "N"):
            for _ in range(n_per_stratum):
                rows.append(
                    {
                        "object_id": f"{pipeline}_{class_code}{oid:08d}",
                        "pipeline_code": pipeline,
                        "class_code": class_code,
                        "pipeline_class": f"{pipeline}_{class_code}",
                        "label": 1 if class_code == "L" else 0,
                        "leakage_group_id": f"{pipeline}_{class_code}{oid:08d}",
                    }
                )
                oid += 1
    frame = pd.DataFrame(rows)
    # Create three duplicate pairs across strata (worst case for grouping).
    frame.loc[1, "leakage_group_id"] = frame.loc[0, "leakage_group_id"]
    frame.loc[n_per_stratum * 2 + 5, "leakage_group_id"] = frame.loc[n_per_stratum + 3, "leakage_group_id"]
    frame.loc[len(frame) - 2, "leakage_group_id"] = frame.loc[len(frame) - 1, "leakage_group_id"]
    return frame


def test_attach_leakage_groups_maps_listed_objects() -> None:
    """Listed objects take the group ID; unlisted objects keep their own."""
    manifest = pd.DataFrame({"object_id": ["a", "b", "c"], "leakage_group_id": ["a", "b", "c"]})
    groups = pd.DataFrame({"object_id": ["b", "c"], "leakage_group_id": ["a", "a"]})
    out = attach_leakage_groups(manifest, groups)
    assert out["leakage_group_id"].tolist() == ["a", "a", "a"]


def test_assign_groups_stratified_never_splits_groups() -> None:
    """No leakage group appears in two partitions and sizes are near target."""
    frame = _toy_manifest()
    split = assign_groups_stratified(frame, strata_column="pipeline_class", seed=42)
    assert_group_isolation(split)
    counts = partition_counts(split)
    total = len(frame)
    assert counts["train"]["objects"] == pytest.approx(0.70 * total, abs=5)
    assert counts["val"]["objects"] == pytest.approx(0.15 * total, abs=5)
    assert counts["test"]["objects"] == pytest.approx(0.15 * total, abs=5)
    # Every original object is assigned exactly once.
    assert split["object_id"].is_unique and len(split) == total


def test_assign_groups_stratified_is_deterministic_and_honours_locks() -> None:
    """The same seed gives the same split and locked objects stay in place."""
    frame = _toy_manifest()
    locked = {frame["object_id"].iloc[0]: "test"}
    first = assign_groups_stratified(frame, "pipeline_class", seed=7, locked=locked)
    second = assign_groups_stratified(frame, "pipeline_class", seed=7, locked=locked)
    assert first["partition"].tolist() == second["partition"].tolist()
    assert first.loc[0, "partition"] == "test"
    other = assign_groups_stratified(frame, "pipeline_class", seed=8, locked=locked)
    assert other["partition"].tolist() != first["partition"].tolist()


def test_assert_group_isolation_detects_violation() -> None:
    """A group spanning two partitions is reported."""
    frame = pd.DataFrame(
        {
            "object_id": ["a", "b"],
            "leakage_group_id": ["g", "g"],
            "partition": ["train", "test"],
        }
    )
    with pytest.raises(ValueError, match="span"):
        assert_group_isolation(frame)

def test_build_grouped_settings_keeps_groups_together() -> None:
    """Every setting has disjoint partitions and no group spans them."""
    from lensed_agn.leakage import PARTITIONS, build_grouped_settings

    frame = _toy_manifest()
    settings, details = build_grouped_settings(frame, seed=42)
    for name, cfg in settings.items():
        all_ids = cfg["train"] + cfg["val"] + cfg["test"]
        assert len(all_ids) == len(set(all_ids))
        subset = frame[frame["object_id"].isin(all_ids)].copy()
        partition = {oid: part for part in PARTITIONS for oid in cfg[part]}
        subset["partition"] = subset["object_id"].map(partition)
        assert subset["partition"].notna().all()
        assert_group_isolation(subset)
    assert details["MIXED"]["train"]["objects"] > details["MIXED"]["val"]["objects"]


def test_build_grouped_settings_excludes_cross_pipeline_groups_from_cross() -> None:
    """A group that spans pipelines is dropped from cross settings but kept in MIXED."""
    from lensed_agn.leakage import build_grouped_settings

    frame = _toy_manifest()
    d1 = frame[frame["pipeline_class"].str.startswith("D1")].index[0]
    d2 = frame[frame["pipeline_class"].str.startswith("D2")].index[0]
    frame.loc[d2, "leakage_group_id"] = frame.loc[d1, "leakage_group_id"]
    spanning_id = frame.loc[d1, "leakage_group_id"]
    group_pipelines = frame.groupby("leakage_group_id")["pipeline_code"].nunique()
    spanning = set(group_pipelines[group_pipelines > 1].index)
    expected_excluded = int(frame["leakage_group_id"].isin(spanning).sum())
    settings, details = build_grouped_settings(frame, seed=3)
    for name in ("D1_TO_D2", "D2_TO_D1"):
        all_ids = settings[name]["train"] + settings[name]["val"] + settings[name]["test"]
        assert frame.loc[d1, "object_id"] not in all_ids
        assert frame.loc[d2, "object_id"] not in all_ids
        assert details[name]["excluded_objects_multipipeline_group"] == expected_excluded
    mixed_ids = settings["MIXED"]["train"] + settings["MIXED"]["val"] + settings["MIXED"]["test"]
    assert frame.loc[d1, "object_id"] in mixed_ids
    assert frame.loc[d2, "object_id"] in mixed_ids
