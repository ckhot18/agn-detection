"""Build the duplicate-aware manifest and grouped splits for raw_v3.

Stage 2 of the leakage work.  Reads the near-duplicate groups found by
``find_near_duplicates_v3.py``, attaches them to the manifest as
``leakage_group_id``, and regenerates the frozen splits so that no leakage group
appears in more than one partition.  The original manifest and splits are left
untouched; every output is versioned.

Outputs:

- ``data/processed_v3/manifest_v3_grouped.parquet``
- ``data/processed_v3/splits_v3_grouped.json``
- ``reports/splits_v3/grouped_split_summary.json``

Run after ``find_near_duplicates_v3.py``.  ``create_splits_v3.py`` also supports
grouped mode directly via ``--group-column``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.leakage import (  # noqa: E402
    PARTITIONS,
    assert_group_isolation,
    attach_leakage_groups,
    partition_counts,
)
from create_splits_v3 import build_grouped_splits_v3_dict  # noqa: E402

SEED = 42


def _old_partition_map(splits_path: Path, setting: str) -> dict[str, str]:
    """Return ``object_id -> partition`` for one setting of an existing split file."""
    if not splits_path.exists():
        return {}
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    cfg = data.get("settings", {}).get(setting, {})
    return {oid: part for part in ("train", "val", "test") for oid in cfg.get(part, [])}


def run_regroup(
    manifest_path: Path,
    duplicate_groups_path: Path,
    manifest_out: Path,
    splits_out: Path,
    summary_out: Path,
    old_splits_path: Path = Path("data/interim_v3/splits_v3.json"),
    seed: int = SEED,
) -> dict[str, Any]:
    """Attach duplicate groups, regenerate splits, validate, and summarise.

    Args:
        manifest_path: Original object-level manifest.
        duplicate_groups_path: CSV from the near-duplicate scan.
        manifest_out: Versioned grouped manifest path.
        splits_out: Versioned grouped splits path.
        summary_out: JSON summary path.
        old_splits_path: Existing splits used only for the before/after count.
        seed: Deterministic seed for group assignment.

    Returns:
        Summary dictionary.
    """
    manifest = pd.read_parquet(manifest_path)
    groups = pd.read_csv(duplicate_groups_path)
    grouped = attach_leakage_groups(manifest, groups)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_parquet(manifest_out, index=False)

    splits_data = build_grouped_splits_v3_dict(grouped, seed=seed)
    splits_out.parent.mkdir(parents=True, exist_ok=True)
    splits_out.write_text(json.dumps(splits_data, indent=2), encoding="utf-8")

    complete = grouped[grouped["is_complete_5band"] == True]  # noqa: E712
    validation: dict[str, Any] = {}
    for setting, cfg in splits_data["settings"].items():
        all_ids = cfg["train"] + cfg["val"] + cfg["test"]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError(f"{setting}: duplicated IDs across partitions")
        subset = complete[complete["object_id"].isin(all_ids)].copy()
        partition = {oid: part for part in PARTITIONS for oid in cfg[part]}
        subset["partition"] = subset["object_id"].map(partition)
        if subset["partition"].isna().any():
            raise ValueError(f"{setting}: IDs missing from the manifest")
        assert_group_isolation(subset)
        old = _old_partition_map(old_splits_path, setting)
        moved = int(
            sum(1 for oid, part in partition.items() if old.get(oid) not in (None, part))
        )
        validation[setting] = {
            "objects": {part: len(cfg[part]) for part in PARTITIONS},
            "counts": partition_counts(subset),
            "objects_moved_vs_old_split": moved,
            "n_leakage_groups": int(subset["leakage_group_id"].nunique()),
        }

    summary = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "seed": seed,
        "group_source": str(duplicate_groups_path),
        "n_grouped_objects": int(len(groups)),
        "n_groups": int(groups["leakage_group_id"].nunique()),
        "settings": validation,
        "details": splits_data["details"],
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(validation, indent=2))
    return summary


def main() -> None:
    """CLI entry point for the grouped manifest and splits."""
    parser = argparse.ArgumentParser(description="Build duplicate-aware manifest and splits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument(
        "--duplicate-groups", type=Path, default=Path("reports/splits_v3/duplicate_groups.csv")
    )
    parser.add_argument(
        "--manifest-out", type=Path, default=Path("data/processed_v3/manifest_v3_grouped.parquet")
    )
    parser.add_argument(
        "--splits-out", type=Path, default=Path("data/processed_v3/splits_v3_grouped.json")
    )
    parser.add_argument(
        "--summary-out", type=Path, default=Path("reports/splits_v3/grouped_split_summary.json")
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_regroup(
        manifest_path=args.manifest,
        duplicate_groups_path=args.duplicate_groups,
        manifest_out=args.manifest_out,
        splits_out=args.splits_out,
        summary_out=args.summary_out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
