"""Integration test for the grouped manifest/splits driver."""

from __future__ import annotations

import json

import pandas as pd

from scripts.regroup_splits_v3 import run_regroup


def _toy_manifest(n_per_stratum: int = 15) -> pd.DataFrame:
    """Balanced manifest with duplicate groups that span strata."""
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
                        "label": 1 if class_code == "L" else 0,
                        "is_complete_5band": True,
                        "leakage_group_id": f"{pipeline}_{class_code}{oid:08d}",
                    }
                )
                oid += 1
    frame = pd.DataFrame(rows)
    # Two duplicate pairs: one within D1, one crossing D1/D2.
    frame.loc[2, "leakage_group_id"] = frame.loc[0, "leakage_group_id"]
    frame.loc[20, "leakage_group_id"] = frame.loc[1, "leakage_group_id"]
    return frame


def test_run_regroup_writes_versioned_outputs_and_keeps_groups_together(tmp_path) -> None:
    """The driver writes the grouped manifest/splits and isolates every group."""
    manifest = _toy_manifest()
    manifest_path = tmp_path / "manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)
    groups = (
        manifest[manifest["leakage_group_id"] != manifest["object_id"]][["object_id", "leakage_group_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    groups_path = tmp_path / "duplicate_groups.csv"
    groups.to_csv(groups_path, index=False)

    summary = run_regroup(
        manifest_path=manifest_path,
        duplicate_groups_path=groups_path,
        manifest_out=tmp_path / "manifest_grouped.parquet",
        splits_out=tmp_path / "splits_grouped.json",
        summary_out=tmp_path / "summary.json",
        old_splits_path=tmp_path / "does_not_exist.json",
        seed=42,
    )
    assert (tmp_path / "manifest_grouped.parquet").is_file()
    assert (tmp_path / "splits_grouped.json").is_file()
    assert (tmp_path / "summary.json").is_file()

    grouped = pd.read_parquet(tmp_path / "manifest_grouped.parquet")
    assert grouped["leakage_group_id"].nunique() < len(grouped)

    splits = json.loads((tmp_path / "splits_grouped.json").read_text())
    for setting, cfg in splits["settings"].items():
        partition = {oid: part for part in ("train", "val", "test") for oid in cfg[part]}
        subset = grouped[grouped["object_id"].isin(partition)].copy()
        subset["partition"] = subset["object_id"].map(partition)
        assert subset.groupby("leakage_group_id")["partition"].nunique().max() == 1, setting
    assert summary["settings"]["MIXED"]["objects_moved_vs_old_split"] == 0  # no old split to compare
