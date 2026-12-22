"""Tests for scripts/create_splits_v3.py."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.create_splits_v3 import build_grouped_splits_v3_dict, build_splits_v3_dict


def _make_manifest(n_per_stratum: int = 20, include_incomplete: bool = True) -> pd.DataFrame:
    rows = []
    for p in ("D1", "D2"):
        for c in ("L", "N"):
            for i in range(n_per_stratum):
                rows.append(
                    {
                        "object_id": f"{p}_{c}{i:08d}",
                        "pipeline_code": p,
                        "class_code": c,
                        "is_complete_5band": True,
                    }
                )
    if include_incomplete:
        rows.append(
            {
                "object_id": "D1_L99999999",
                "pipeline_code": "D1",
                "class_code": "L",
                "is_complete_5band": False,
            }
        )
    return pd.DataFrame(rows)


def test_splits_v3_deterministic_and_leakage_free() -> None:
    df = _make_manifest(n_per_stratum=20, include_incomplete=True)
    s1 = build_splits_v3_dict(df, seed=42)
    s2 = build_splits_v3_dict(df, seed=42)
    assert s1 == s2
    assert s1["complete_5band_objects"] == 80
    assert s1["total_manifest_objects"] == 81

    # Incomplete object must not appear anywhere
    all_mixed = set(s1["settings"]["MIXED"]["train"]) | set(s1["settings"]["MIXED"]["val"]) | set(s1["settings"]["MIXED"]["test"])
    assert "D1_L99999999" not in all_mixed
    assert len(all_mixed) == 80

    # Zero overlap in all settings
    for name, cfg in s1["settings"].items():
        tr, va, te = set(cfg["train"]), set(cfg["val"]), set(cfg["test"])
        assert not (tr & va) and not (tr & te) and not (va & te), f"Overlap in {name}"

    # Target domain test composition
    assert all(oid.startswith("D2_") for oid in s1["settings"]["D1_TO_D2"]["test"])
    assert all(oid.startswith("D1_") for oid in s1["settings"]["D2_TO_D1"]["test"])


def test_splits_v3_invalid_manifests_raise() -> None:
    df = _make_manifest(n_per_stratum=10)
    with pytest.raises(ValueError, match="missing required columns"):
        build_splits_v3_dict(df.drop(columns=["is_complete_5band"]))

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        build_splits_v3_dict(dup_df)

    none_complete = df.copy()
    none_complete["is_complete_5band"] = False
    with pytest.raises(ValueError, match="No complete 5-band objects"):
        build_splits_v3_dict(none_complete)

def test_grouped_splits_v3_keep_groups_together() -> None:
    """Grouped mode never places one leakage group in two partitions."""
    df = _make_manifest(n_per_stratum=20, include_incomplete=False)
    df["label"] = df["class_code"].eq("L").astype(int)
    df["leakage_group_id"] = df["object_id"]
    # Force a cross-stratum duplicate group (D1_L and D2_N rows).
    df.loc[1, "leakage_group_id"] = df.loc[0, "leakage_group_id"]
    df.loc[61, "leakage_group_id"] = df.loc[0, "leakage_group_id"]

    grouped = build_grouped_splits_v3_dict(df, seed=42)
    assert grouped["grouping"] == "leakage_group_id"
    assert grouped["complete_5band_objects"] == len(df)
    for name, cfg in grouped["settings"].items():
        all_ids = cfg["train"] + cfg["val"] + cfg["test"]
        assert len(all_ids) == len(set(all_ids))
        partition = {oid: part for part in ("train", "val", "test") for oid in cfg[part]}
        subset = df[df["object_id"].isin(partition)].copy()
        subset["partition"] = subset["object_id"].map(partition)
        spans = subset.groupby("leakage_group_id")["partition"].nunique()
        assert (spans <= 1).all(), f"Group spans partitions in {name}"
    assert all(oid.startswith("D2_") for oid in grouped["settings"]["D1_TO_D2"]["test"])
