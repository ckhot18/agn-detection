"""Leakage-aware grouping and grouped stratified splitting.

Object-level splits assume that every ``object_id`` is an independent sample.
The leakage audit in ``reports/leakage_audit_v3`` found strict near-duplicate
images whose IDs are unrelated, so a split must keep those duplicates together.
This module provides:

- :func:`attach_leakage_groups` - merge duplicate groups into a manifest;
- :func:`assign_groups_stratified` - assign whole groups to train/val/test so
  that no group is split and the per-stratum sizes stay close to their targets.

The assignment is deterministic for a fixed seed and is designed for the common
case where almost every group is a singleton: groups are visited from largest
to smallest after a seeded shuffle, and each group goes to the partition where
it fills the most of the remaining per-stratum quota.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PARTITIONS: tuple[str, ...] = ("train", "val", "test")
DEFAULT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


def attach_leakage_groups(
    manifest_df: pd.DataFrame, groups_df: pd.DataFrame
) -> pd.DataFrame:
    """Return a copy of ``manifest_df`` with duplicate-aware ``leakage_group_id``.

    Args:
        manifest_df: Object-level manifest.
        groups_df: Frame with ``object_id`` and ``leakage_group_id`` for objects
            in a near-duplicate group.  Objects not listed keep their own
            object ID as the group.

    Returns:
        Copy of the manifest with ``leakage_group_id`` replaced where grouped.
    """
    out = manifest_df.copy()
    mapping = dict(zip(groups_df["object_id"], groups_df["leakage_group_id"]))
    out["leakage_group_id"] = [
        mapping.get(oid, oid) for oid in out["object_id"]
    ]
    return out


def assign_groups_stratified(
    frame: pd.DataFrame,
    strata_column: str,
    group_column: str = "leakage_group_id",
    ratios: dict[str, float] = DEFAULT_RATIOS,
    seed: int = 42,
    locked: dict[str, str] | None = None,
    partitions: tuple[str, ...] = PARTITIONS,
) -> pd.DataFrame:
    """Assign whole groups to partitions with near-target per-stratum sizes.

    Args:
        frame: Objects to split.  Must contain ``strata_column`` and
            ``group_column``.
        strata_column: Column defining strata (e.g. ``"pipeline_class"``).
        group_column: Column defining atomic groups.
        ratios: Target fraction per partition; must sum to 1 over
            ``partitions``.
        seed: Seed for the deterministic group order.
        locked: Optional mapping ``object_id -> partition``.  Locked objects
            are placed first and reduce the remaining quota.
        partitions: Partitions that may receive objects.  Use a subset for
            one-sided splits (e.g. only train/val for the source pipeline).

    Returns:
        Copy of ``frame`` with a ``partition`` column.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    if set(ratios) - set(partitions):
        raise ValueError(f"ratios keys {sorted(ratios)} must be within partitions {partitions}")
    frame = frame.reset_index(drop=True).copy()
    strata = frame[strata_column].astype(str).to_numpy()
    unique_strata = sorted(set(strata))
    n_by_stratum = {s: int((strata == s).sum()) for s in unique_strata}
    target = {
        s: {part: ratios.get(part, 0.0) * n_by_stratum[s] for part in partitions}
        for s in unique_strata
    }
    remaining = {s: dict(target[s]) for s in unique_strata}
    assignment: dict[int, str] = {}

    locked = locked or {}
    for idx, row in enumerate(frame.itertuples(index=False)):
        oid = getattr(row, "object_id")
        if oid in locked:
            part = locked[oid]
            if part not in partitions:
                raise ValueError(f"Locked partition {part!r} is not in {partitions}")
            assignment[idx] = part
            remaining[str(getattr(row, strata_column))][part] -= 1

    groups: dict[str, list[int]] = {}
    for idx, group in enumerate(frame[group_column].astype(str)):
        if idx not in assignment:
            groups.setdefault(group, []).append(idx)

    rng = np.random.default_rng(seed)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: len(groups[g]), reverse=True)  # stable: keeps shuffle for ties

    for group in order:
        members = groups[group]
        counts: dict[str, int] = {}
        for idx in members:
            s = strata[idx]
            counts[s] = counts.get(s, 0) + 1
        best_part, best_score = partitions[0], -1.0
        for part in partitions:
            score = 0.0
            for s, count in counts.items():
                capacity = max(remaining[s][part], 0.0)
                score += min(count, capacity) / max(target[s][part], 1.0)
            if score > best_score:
                best_part, best_score = part, score
        for idx in members:
            assignment[idx] = best_part
            remaining[strata[idx]][best_part] -= 1

    frame["partition"] = [assignment[i] for i in range(len(frame))]
    return frame


def build_grouped_settings(
    complete_df: pd.DataFrame,
    seed: int = 42,
    ratios: dict[str, float] = DEFAULT_RATIOS,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Build `MIXED`, `D1_TO_D2`, and `D2_TO_D1` with whole leakage groups.

    For the cross-pipeline settings a group that contains objects from both
    pipelines cannot be placed without breaking either the domain protocol or
    group integrity, so it is excluded from that setting and counted in the
    returned details.

    Args:
        complete_df: Complete five-band manifest rows with ``object_id``,
            ``pipeline_code``, ``class_code``, ``label``, and
            ``leakage_group_id``.
        seed: Deterministic seed.
        ratios: Train/val/test ratios for the `MIXED` setting.

    Returns:
        Tuple of (settings dict with train/val/test ID lists, details dict).
    """
    frame = complete_df.copy()
    frame["pipeline_class"] = frame["pipeline_code"].astype(str) + "_" + frame["class_code"].astype(str)

    mixed = assign_groups_stratified(frame, "pipeline_class", ratios=ratios, seed=seed)
    assert_group_isolation(mixed)
    settings: dict[str, dict[str, list[str]]] = {
        "MIXED": {
            part: sorted(mixed.loc[mixed["partition"] == part, "object_id"].tolist())
            for part in PARTITIONS
        }
    }
    details: dict[str, Any] = {"MIXED": partition_counts(mixed)}

    group_pipelines = frame.groupby("leakage_group_id")["pipeline_code"].nunique()
    spanning = set(group_pipelines[group_pipelines > 1].index)
    for source, target, name in (
        ("D1", "D2", "D1_TO_D2"),
        ("D2", "D1", "D2_TO_D1"),
    ):
        excluded = frame[frame["leakage_group_id"].isin(spanning)]
        sub = frame[~frame["leakage_group_id"].isin(spanning)]
        source_df = sub[sub["pipeline_code"] == source]
        target_df = sub[sub["pipeline_code"] == target]
        # Keep the historical source train/val proportions (about 82/18).
        source_split = assign_groups_stratified(
            source_df,
            "pipeline_class",
            ratios={"train": 0.8235, "val": 0.1765},
            seed=seed,
            partitions=("train", "val"),
        )
        assert_group_isolation(source_split)
        settings[name] = {
            "train": sorted(source_split.loc[source_split["partition"] == "train", "object_id"].tolist()),
            "val": sorted(source_split.loc[source_split["partition"] == "val", "object_id"].tolist()),
            "test": sorted(target_df["object_id"].tolist()),
        }
        details[name] = {
            "excluded_objects_multipipeline_group": int(len(excluded)),
            "excluded_ids_sample": sorted(excluded["object_id"].tolist())[:10],
            "source_counts": partition_counts(source_split),
            "target_test_objects": int(len(target_df)),
        }
    return settings, details


def partition_counts(
    frame: pd.DataFrame, group_column: str = "leakage_group_id"
) -> dict[str, dict[str, int]]:
    """Return object and group counts per partition (for reports and assertions)."""
    out: dict[str, dict[str, int]] = {}
    for part in PARTITIONS:
        sub = frame[frame["partition"] == part]
        out[part] = {
            "objects": int(len(sub)),
            "groups": int(sub[group_column].nunique()),
            "lens_fraction": round(float(sub["label"].mean()), 4) if len(sub) else float("nan"),
        }
    return out


def assert_group_isolation(
    frame: pd.DataFrame, group_column: str = "leakage_group_id"
) -> None:
    """Raise if any group appears in more than one partition."""
    spans = frame.groupby(group_column)["partition"].nunique()
    bad = spans[spans > 1]
    if len(bad):
        raise ValueError(f"{len(bad)} leakage groups span multiple partitions")
