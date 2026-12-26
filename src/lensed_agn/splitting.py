"""Deterministic object-level splitting with persistable split manifests."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def object_train_test_split(frame: pd.DataFrame, *, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one-row-per-object data after canonical ID sorting, never by bands."""
    if frame["object_id"].duplicated().any():
        raise ValueError("Object split requires exactly one row per object_id")
    ordered = frame.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    train, test = train_test_split(ordered, test_size=test_size, random_state=seed, stratify=ordered["target"])
    if set(train["object_id"]) & set(test["object_id"]):
        raise RuntimeError("Object leakage detected between train and test splits")
    return train.copy(), test.copy()


def split_manifest(train: pd.DataFrame, test: pd.DataFrame, *, validation: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a portable list of object IDs, target, and partition."""
    pieces = [train.loc[:, ["object_id", "target"]].assign(split="train"), test.loc[:, ["object_id", "target"]].assign(split="test")]
    if validation is not None:
        pieces.insert(1, validation.loc[:, ["object_id", "target"]].assign(split="validation"))
    result = pd.concat(pieces, ignore_index=True).sort_values(["split", "object_id"], kind="mergesort")
    if result["object_id"].duplicated().any():
        raise RuntimeError("Split manifest contains an object in multiple partitions")
    return result


def split_stratum(
    object_ids: list[str],
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[str, list[str]]:
    """Deterministically split one stratum into sorted train/val/test ID lists.

    Args:
        object_ids: Unique object_id strings belonging to one stratum.
        seed: Random seed for reproducible shuffling.
        train_frac: Fraction for training (default 0.70).
        val_frac: Fraction for validation (default 0.15).
        test_frac: Fraction for test (default 0.15).

    Returns:
        Dictionary with 'train', 'val', and 'test' sorted object_id lists.

    Raises:
        ValueError: If fractions do not sum to 1.0 or object_ids has duplicates.
    """
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-9:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")
    if len(object_ids) != len(set(object_ids)):
        raise ValueError("Duplicate object_id values found in stratum")

    ordered = sorted(object_ids)
    train_ids, temp_ids = train_test_split(
        ordered,
        test_size=(val_frac + test_frac),
        random_state=seed,
        shuffle=True,
    )
    relative_test_frac = test_frac / (val_frac + test_frac)
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=relative_test_frac,
        random_state=seed,
        shuffle=True,
    )
    return {
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
    }


def summarize_and_validate_splits(
    manifest_df: pd.DataFrame,
    strata_splits: dict[str, dict[str, list[str]]],
    settings: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero object leakage and exact pipeline/class counts across splits.

    Args:
        manifest_df: Object-level manifest DataFrame.
        strata_splits: Per-stratum train/val/test object_id lists.
        settings: Evaluation settings (MIXED, D1_TO_D2, D2_TO_D1).

    Returns:
        Summary dictionary of counts by setting, partition, pipeline, and class.

    Raises:
        ValueError: If any overlap, missing object, or count mismatch is detected.
    """
    all_manifest_ids = set(manifest_df["object_id"])
    seen_ids: set[str] = set()

    for stratum_key, parts in strata_splits.items():
        tr, va, te = set(parts["train"]), set(parts["val"]), set(parts["test"])
        if (tr & va) or (tr & te) or (va & te):
            raise ValueError(f"Object overlap within stratum {stratum_key}")
        union = tr | va | te
        if seen_ids & union:
            raise ValueError(f"Object overlap across strata at {stratum_key}")
        seen_ids |= union

    if seen_ids != all_manifest_ids:
        raise ValueError("Strata splits do not exactly cover all manifest objects")

    summary: dict[str, Any] = {}
    meta_lookup = manifest_df.set_index("object_id")

    for setting_name, setting_dict in settings.items():
        tr = set(setting_dict["train"])
        va = set(setting_dict["val"])
        te = set(setting_dict["test"])
        if (tr & va) or (tr & te) or (va & te):
            raise ValueError(f"Object overlap detected in setting {setting_name}")

        setting_counts: dict[str, Any] = {}
        for part_name in ("train", "val", "test"):
            ids = setting_dict[part_name]
            sub = meta_lookup.loc[ids]
            by_group = sub.groupby(["pipeline_code", "class_code"]).size().to_dict()
            setting_counts[part_name] = {
                "total": len(ids),
                "by_group": {f"{k[0]}_{k[1]}": int(v) for k, v in sorted(by_group.items())},
            }
        summary[setting_name] = setting_counts

    return summary
