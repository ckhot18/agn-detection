"""Create fixed, leakage-safe object-level splits for raw_v3.

Reads data/interim_v3/manifest_v3.parquet, filters to complete 5-band objects
(is_complete_5band == True), stratifies 70% / 15% / 15% (train / val / test)
independently within each of (D1_L, D1_N, D2_L, D2_N) using seed=42, and
writes data/interim_v3/splits_v3.json defining MIXED, D1_TO_D2, and D2_TO_D1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.leakage import build_grouped_settings  # noqa: E402
from lensed_agn.splitting import split_stratum, summarize_and_validate_splits  # noqa: E402


DEFAULT_SEED = 42
REQUIRED_COLUMNS = ("object_id", "pipeline_code", "class_code", "is_complete_5band")


def build_splits_v3_dict(manifest_df: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Create and validate MIXED, D1_TO_D2, and D2_TO_D1 splits from manifest_v3.

    Args:
        manifest_df: Object-level manifest_v3 DataFrame.
        seed: Deterministic random seed.

    Returns:
        JSON-serializable dictionary containing metadata, per-stratum splits,
        evaluation settings, and per-partition counts.

    Raises:
        ValueError: If required columns are missing, object_id has duplicates,
            no complete 5-band objects exist, or any expected stratum is missing.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required columns: {missing_cols}")

    if manifest_df["object_id"].isna().any() or manifest_df["object_id"].duplicated().any():
        raise ValueError("Manifest object_id must be non-null and unique")

    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    if complete_df.empty:
        raise ValueError("No complete 5-band objects (is_complete_5band == True) found")

    strata_splits: dict[str, dict[str, list[str]]] = {}
    for (pipeline_code, class_code), group in complete_df.groupby(["pipeline_code", "class_code"]):
        stratum_key = f"{pipeline_code}_{class_code}"
        strata_splits[stratum_key] = split_stratum(
            group["object_id"].astype(str).tolist(),
            seed=seed,
        )

    expected_strata = ("D1_L", "D1_N", "D2_L", "D2_N")
    missing_strata = [s for s in expected_strata if s not in strata_splits]
    if missing_strata:
        raise ValueError(f"Missing expected strata in complete objects: {missing_strata}")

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
            "description": "Train on D1 train, select on D1 val, evaluate on held-out D2 test.",
            "train": d1_train,
            "val": d1_val,
            "test": d2_test,
        },
        "D2_TO_D1": {
            "description": "Train on D2 train, select on D2 val, evaluate on held-out D1 test.",
            "train": d2_train,
            "val": d2_val,
            "test": d1_test,
        },
    }

    counts_summary = summarize_and_validate_splits(complete_df, strata_splits, settings)

    return {
        "dataset_version": "raw_v3",
        "seed": seed,
        "total_manifest_objects": int(len(manifest_df)),
        "complete_5band_objects": int(len(complete_df)),
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratification": list(expected_strata),
        "counts_summary": counts_summary,
        "strata": strata_splits,
        "settings": settings,
    }


def build_grouped_splits_v3_dict(
    manifest_df: pd.DataFrame, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Create splits that keep every ``leakage_group_id`` in one partition.

    This is the duplicate-aware counterpart of :func:`build_splits_v3_dict`.
    The manifest must already carry a meaningful ``leakage_group_id`` (for
    example produced by ``build_manifest_v3.py --duplicate-groups``).

    Args:
        manifest_df: Object-level manifest with ``leakage_group_id``.
        seed: Deterministic random seed.

    Returns:
        JSON-serializable dictionary with the grouped ``MIXED``,
        ``D1_TO_D2``, and ``D2_TO_D1`` settings plus per-setting details.
    """
    if "leakage_group_id" not in manifest_df.columns:
        raise ValueError("Manifest is missing leakage_group_id")
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    if complete_df.empty:
        raise ValueError("No complete 5-band objects found")
    settings, details = build_grouped_settings(complete_df, seed=seed)
    return {
        "dataset_version": "raw_v3",
        "seed": seed,
        "grouping": "leakage_group_id",
        "total_manifest_objects": int(len(manifest_df)),
        "complete_5band_objects": int(len(complete_df)),
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "settings": settings,
        "details": details,
    }


def main() -> None:
    """CLI entry point to create and validate data/interim_v3/splits_v3.json."""
    parser = argparse.ArgumentParser(description="Create fixed object-level v3 splits.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim_v3/manifest_v3.parquet"),
        help="Path to manifest_v3.parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim_v3/splits_v3.json"),
        help="Output path for splits_v3.json.",
    )
    parser.add_argument(
        "--group-column",
        type=str,
        default=None,
        help="If set (e.g. leakage_group_id), build duplicate-aware grouped splits.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    if args.group_column is not None:
        if args.group_column not in manifest_df.columns:
            raise ValueError(f"Manifest has no column {args.group_column!r}")
        manifest_df = manifest_df.rename(columns={args.group_column: "leakage_group_id"})
        splits_data = build_grouped_splits_v3_dict(manifest_df, seed=args.seed)
    else:
        splits_data = build_splits_v3_dict(manifest_df, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(splits_data, indent=2), encoding="utf-8")

    print(f"Saved validated v3 splits to {args.output} (seed={args.seed})")
    if "counts_summary" in splits_data:
        print(json.dumps(splits_data["counts_summary"], indent=2))
    else:
        print(json.dumps({name: {p: len(v[p]) for p in ("train", "val", "test")} for name, v in splits_data["settings"].items()}, indent=2))


if __name__ == "__main__":
    main()
