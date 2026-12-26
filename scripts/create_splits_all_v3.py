"""Extend raw_v3 splits to include all 199,996 objects (complete + incomplete).

The original ``splits_v3.json`` contains only the 119,049 complete five-band
objects.  This script keeps those assignments unchanged and deterministically
splits the 80,947 incomplete-band objects (70/15/15 within each
pipeline x class stratum, seed 42) so masked models can train on every object.

Output: ``data/interim_v3/splits_v3_all.json`` with settings
``ALL_MIXED``, ``ALL_D1_TO_D2``, and ``ALL_D2_TO_D1`` plus per-stratum
complete/incomplete lists and validation counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lensed_agn.splitting import split_stratum  # noqa: E402

DEFAULT_SEED = 42
EXPECTED_STRATA = ("D1_L", "D1_N", "D2_L", "D2_N")


def _stratified_lists(
    frame: pd.DataFrame,
    seed: int,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, list[str]], dict[str, list[str]]]:
    """Split one population into per-stratum partitions and D1/D2 aggregates."""
    strata: dict[str, dict[str, list[str]]] = {}
    for (pipeline_code, class_code), group in frame.groupby(["pipeline_code", "class_code"]):
        key = f"{pipeline_code}_{class_code}"
        strata[key] = split_stratum(group["object_id"].astype(str).tolist(), seed=seed)
    missing = [key for key in EXPECTED_STRATA if key not in strata]
    if missing:
        raise ValueError(f"Missing expected strata: {missing}")
    d1 = {
        split: sorted(strata["D1_L"][split] + strata["D1_N"][split])
        for split in ("train", "val", "test")
    }
    d2 = {
        split: sorted(strata["D2_L"][split] + strata["D2_N"][split])
        for split in ("train", "val", "test")
    }
    return strata, d1, d2


def build_all_objects_splits(
    manifest_df: pd.DataFrame,
    base_splits: dict[str, Any],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Combine existing complete-object splits with new incomplete-object splits."""
    if manifest_df["object_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate object_id values")
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    incomplete_df = manifest_df[manifest_df["is_complete_5band"] == False].copy()  # noqa: E712

    # Verify base splits cover exactly the complete-object population.
    base_mixed = base_splits["settings"]["MIXED"]
    base_ids = set(base_mixed["train"]) | set(base_mixed["val"]) | set(base_mixed["test"])
    if base_ids != set(complete_df["object_id"]):
        raise ValueError("Base splits_v3 complete IDs do not match manifest complete objects")

    incom_strata, inc_d1, inc_d2 = _stratified_lists(incomplete_df, seed=seed)
    base = base_splits["settings"]

    def _combine(strata: dict[str, dict[str, list[str]]], part: str) -> list[str]:
        """Flatten a partition across strata."""
        return sorted(oid for stratum in strata.values() for oid in stratum[part])

    settings = {
        "ALL_MIXED": {
            "description": "Complete + incomplete objects; MIXED train/val/test.",
            "train": sorted(base["MIXED"]["train"] + _combine(incom_strata, "train")),
            "val": sorted(base["MIXED"]["val"] + _combine(incom_strata, "val")),
            "test": sorted(base["MIXED"]["test"] + _combine(incom_strata, "test")),
        },
        "ALL_D1_TO_D2": {
            "description": "Complete + incomplete D1 train/val; held-out D2 test.",
            "train": sorted(base["D1_TO_D2"]["train"] + inc_d1["train"]),
            "val": sorted(base["D1_TO_D2"]["val"] + inc_d1["val"]),
            "test": sorted(base["D1_TO_D2"]["test"] + inc_d2["test"]),
        },
        "ALL_D2_TO_D1": {
            "description": "Complete + incomplete D2 train/val; held-out D1 test.",
            "train": sorted(base["D2_TO_D1"]["train"] + inc_d2["train"]),
            "val": sorted(base["D2_TO_D1"]["val"] + inc_d2["val"]),
            "test": sorted(base["D2_TO_D1"]["test"] + inc_d1["test"]),
        },
    }

    complete_set = set(complete_df["object_id"])
    incomplete_set = set(incomplete_df["object_id"])
    counts_summary: dict[str, Any] = {}
    for setting_name, parts in settings.items():
        sets = {name: set(parts[name]) for name in ("train", "val", "test")}
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and sets[a] & sets[b]:
                    raise RuntimeError(f"Overlap between {a} and {b} in {setting_name}")
        counts_summary[setting_name] = {}
        for name, ids in sets.items():
            counts_summary[setting_name][name] = {
                "total": len(ids),
                "complete": len(ids & complete_set),
                "incomplete": len(ids & incomplete_set),
            }
        union = sets["train"] | sets["val"] | sets["test"]
        if setting_name == "ALL_MIXED" and union != complete_set | incomplete_set:
            raise RuntimeError("ALL_MIXED does not cover all manifest objects exactly once")

    return {
        "dataset_version": "raw_v3",
        "seed": seed,
        "total_manifest_objects": int(len(manifest_df)),
        "complete_5band_objects": int(len(complete_df)),
        "incomplete_band_objects": int(len(incomplete_df)),
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratification": list(EXPECTED_STRATA),
        "counts_summary": counts_summary,
        "complete_strata": base_splits["strata"],
        "incomplete_strata": incom_strata,
        "complete_settings": base,
        "settings": settings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create all-object raw_v3 splits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--base-splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--output", type=Path, default=Path("data/interim_v3/splits_v3_all.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    base_splits = json.loads(args.base_splits.read_text(encoding="utf-8"))
    result = build_all_objects_splits(manifest_df, base_splits, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved all-object splits to {args.output}")
    print(json.dumps(result["counts_summary"], indent=2))


if __name__ == "__main__":
    main()
