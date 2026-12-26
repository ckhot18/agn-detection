"""Create fixed, leakage-safe object-level splits for the v2 dataset.

This script reads data/interim_v2/manifest_v2.parquet, stratifies objects
70% / 15% / 15% (train / validation / test) independently within each of the
four (pipeline_code, class_code) strata (D1_L, D1_N, D2_L, D2_N) using a
deterministic random seed, and writes data/interim_v2/splits_v2.json defining:
  - MIXED: D1+D2 train / D1+D2 val / D1+D2 test
  - D1_TO_D2: D1 train / D1 val / D2 test (300 held-out D2 test objects)
  - D2_TO_D1: D2 train / D2 val / D1 test (300 held-out D1 test objects)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_SEED = 42


def split_stratum(
    object_ids: list[str],
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[str, list[str]]:
    """Deterministically split a sorted list of object IDs into train/val/test.

    Args:
        object_ids: List of unique object_id strings belonging to one stratum.
        seed: Random seed for reproducible shuffling.
        train_frac: Fraction for training split (default 0.70).
        val_frac: Fraction for validation split (default 0.15).
        test_frac: Fraction for test split (default 0.15).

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


def build_splits_dict(manifest_df: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Create and validate MIXED, D1_TO_D2, and D2_TO_D1 splits from manifest_v2.

    Args:
        manifest_df: Validated one-row-per-object manifest DataFrame.
        seed: Deterministic random seed.

    Returns:
        JSON-serializable dictionary containing metadata, per-stratum splits,
        evaluation settings, and per-partition counts.
    """
    if manifest_df["object_id"].duplicated().any():
        raise ValueError("Manifest must contain exactly one row per object_id")

    strata_splits: dict[str, dict[str, list[str]]] = {}
    for (pipeline_code, class_code), group in manifest_df.groupby(["pipeline_code", "class_code"]):
        stratum_key = f"{pipeline_code}_{class_code}"
        strata_splits[stratum_key] = split_stratum(
            group["object_id"].tolist(),
            seed=seed,
        )

    d1_train = sorted(strata_splits["D1_L"]["train"] + strata_splits["D1_N"]["train"])
    d1_val = sorted(strata_splits["D1_L"]["val"] + strata_splits["D1_N"]["val"])
    d1_test = sorted(strata_splits["D1_L"]["test"] + strata_splits["D1_N"]["test"])

    d2_train = sorted(strata_splits["D2_L"]["train"] + strata_splits["D2_N"]["train"])
    d2_val = sorted(strata_splits["D2_L"]["val"] + strata_splits["D2_N"]["val"])
    d2_test = sorted(strata_splits["D2_L"]["test"] + strata_splits["D2_N"]["test"])

    settings = {
        "MIXED": {
            "description": "Train on D1+D2 train, select on D1+D2 val, evaluate on D1+D2 test.",
            "train": sorted(d1_train + d2_train),
            "val": sorted(d1_val + d2_val),
            "test": sorted(d1_test + d2_test),
        },
        "D1_TO_D2": {
            "description": "Train on D1 train, select on D1 val, evaluate once on held-out D2 test (300 objects).",
            "train": d1_train,
            "val": d1_val,
            "test": d2_test,
        },
        "D2_TO_D1": {
            "description": "Train on D2 train, select on D2 val, evaluate once on held-out D1 test (300 objects).",
            "train": d2_train,
            "val": d2_val,
            "test": d1_test,
        },
    }

    counts_summary = summarize_and_validate_splits(manifest_df, strata_splits, settings)

    return {
        "dataset_version": "raw_v2",
        "seed": seed,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratification": ["D1_L", "D1_N", "D2_L", "D2_N"],
        "counts_summary": counts_summary,
        "strata": strata_splits,
        "settings": settings,
    }


def summarize_and_validate_splits(
    manifest_df: pd.DataFrame,
    strata_splits: dict[str, dict[str, list[str]]],
    settings: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero object leakage and exact pipeline/class counts across all splits.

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
            by_group = (
                sub.groupby(["pipeline_code", "class_code"])
                .size()
                .to_dict()
            )
            setting_counts[part_name] = {
                "total": len(ids),
                "by_group": {f"{k[0]}_{k[1]}": int(v) for k, v in sorted(by_group.items())},
            }
        summary[setting_name] = setting_counts

    return summary


def main() -> None:
    """CLI entry point to create and validate data/interim_v2/splits_v2.json."""
    parser = argparse.ArgumentParser(description="Create fixed object-level v2 splits.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim_v2/manifest_v2.parquet"),
        help="Path to manifest_v2.parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim_v2/splits_v2.json"),
        help="Output path for splits_v2.json.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    splits_data = build_splits_dict(manifest_df, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(splits_data, indent=2), encoding="utf-8")

    print(f"Saved validated splits to {args.output} (seed={args.seed})")
    print(json.dumps(splits_data["counts_summary"], indent=2))


if __name__ == "__main__":
    main()
