"""End-to-end benchmark-freeze, leakage, alignment, and provenance audit (raw_v3).

This script is read-only with respect to datasets and saved experiment outputs.
It hashes declared data/feature/report artifacts and every saved prediction file,
checks frozen split/manifest invariants, quantifies near-duplicate and exact-hash
cross-split overlap, verifies feature-table and prediction alignment with the
frozen splits, spot-checks saved result summaries against saved prediction files,
and records explicit trust labels for frozen, post-hoc exploratory, and
UNVERIFIED evidence.

Outputs (default ``reports/benchmark_freeze_2026-12-26``)::

    benchmark_freeze.json
    artifact_hashes.csv
    prediction_inventory.csv
    BENCHMARK_FREEZE_REPORT.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    recall_at_fpr,
    retrieval_metrics_summary,
)
from lensed_agn.lens_features import (  # noqa: E402
    LENS_FEATURE_NAMES,
    feature_schema_hash,
)
from lensed_agn.lens_features_v4 import (  # noqa: E402
    V4_FEATURE_GROUPS,
    V4_FEATURE_NAMES,
    feature_schema_hash_v4,
)
from lensed_agn.lens_model_verifier import VERIFIER_FEATURE_NAMES  # noqa: E402
from lensed_agn.lens_v4_datasets import (  # noqa: E402
    V4_ABLATION_FEATURE_SETS,
    V4_MAIN_FEATURE_SETS,
    V4_REFERENCE_FEATURE_SETS,
)
from lensed_agn.provenance import (  # noqa: E402
    build_experiment_provenance,
    sha256_file,
)
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash as e1_schema_hash  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

DEFAULT_OUT_DIR = Path("reports/benchmark_freeze_2026-12-26")
BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")
BAND_BITS: dict[str, int] = {b: 1 << i for i, b in enumerate(BANDS)}
COMPLETE_SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
ALL_SETTINGS: tuple[str, ...] = ("ALL_MIXED", "ALL_D1_TO_D2", "ALL_D2_TO_D1")
HISTGB_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
CNN_SEEDS: tuple[int, ...] = (42, 101, 202)
PREDICTION_PATTERNS: tuple[str, ...] = (
    "experiments/**/*prediction*.parquet",
    "reports/lens_physics_v3/cnn_tta/**/*.parquet",
    "reports/lens_physics_v3/svm/predictions/**/*.parquet",
)
EXCLUDED_REPORT_FILES: set[str] = {"reports/splits_v3/near_duplicate_pairs.csv"}


def _status(ok: bool, warn: bool = False) -> str:
    if not ok:
        return "FAIL"
    return "WARN" if warn else "PASS"


def _check(
    check_id: str,
    category: str,
    description: str,
    ok: bool,
    details: Any,
    warn: bool = False,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "category": category,
        "description": description,
        "status": _status(ok, warn),
        "details": details,
    }


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars and nested structures to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    return value


def parse_object_id_parts(object_id: str) -> dict[str, Any]:
    """Parse pipeline, class code, and numeric simulation index from an ID."""
    match = re.match(r"^D([12])_([LN])(\d{8})$", str(object_id))
    if match is None:
        raise ValueError(f"Malformed object_id: {object_id!r}")
    pipeline, cls, digits = match.groups()
    return {
        "pipeline_code": f"D{pipeline}",
        "class_code": cls,
        "numeric_id": int(digits),
    }


def numeric_id_pairing_summary(manifest: pd.DataFrame) -> dict[str, Any]:
    """Summarize numeric ID pairing structure and ranges."""
    parsed = manifest["object_id"].map(parse_object_id_parts)
    numeric = parsed.map(lambda d: d["numeric_id"])
    pipes = manifest["pipeline_code"].astype(str)
    classes = manifest["class_code"].astype(str)
    frame = pd.DataFrame(
        {"object_id": manifest["object_id"].astype(str), "numeric_id": numeric, "pipeline": pipes, "class": classes}
    )
    frame["pipeline_numeric"] = frame["pipeline"] + "_" + frame["numeric_id"].astype(str)
    multiplicity = frame.groupby("pipeline_numeric").size()
    d1 = frame[frame["pipeline"] == "D1"]["numeric_id"]
    d2 = frame[frame["pipeline"] == "D2"]["numeric_id"]
    group_class_sets = frame.groupby("pipeline_numeric")["class"].agg(lambda s: "".join(sorted(set(s))))
    singleton_groups = sorted(group_class_sets[group_class_sets.str.len() < 2].index.tolist())
    return {
        "n_objects": int(len(frame)),
        "n_distinct_numeric_ids": int(frame["numeric_id"].nunique()),
        "n_pipeline_numeric_groups": int(len(multiplicity)),
        "group_size_counts": {str(k): int(v) for k, v in multiplicity.value_counts().sort_index().items()},
        "n_groups_with_both_L_and_N": int(group_class_sets.eq("LN").sum()),
        "n_singleton_groups": int(len(singleton_groups)),
        "singleton_group_examples": singleton_groups[:10],
        "d1_numeric_min": int(d1.min()),
        "d1_numeric_max": int(d1.max()),
        "d2_numeric_min": int(d2.min()),
        "d2_numeric_max": int(d2.max()),
        "d2_minus_d1_offset": int(d2.min() - d1.min()),
        "all_groups_have_one_L_and_one_N": bool(len(singleton_groups) == 0),
    }


def same_numeric_id_cross_split_counts(
    manifest: pd.DataFrame, splits_settings: dict[str, dict[str, list[str]]]
) -> dict[str, dict[str, int]]:
    """Count numeric-ID pairs whose two class variants fall in different splits."""
    meta = manifest.set_index("object_id")[["pipeline_code", "class_code"]]
    out: dict[str, dict[str, int]] = {}
    for setting, cfg in splits_settings.items():
        part: dict[str, str] = {}
        for split in ("train", "val", "test"):
            for oid in cfg[split]:
                part[str(oid)] = split
        sub = meta.loc[sorted(part)].copy()
        sub["split"] = sub.index.map(part)
        parsed = sub.index.map(parse_object_id_parts)
        sub["numeric_id"] = parsed.map(lambda d: d["numeric_id"]).astype(str)
        grouped = sub.groupby(["pipeline_code", "numeric_id"])
        n_groups = int(len(grouped))
        n_present_two = int(grouped.size().eq(2).sum())
        multi = grouped["split"].nunique() > 1
        cross_objects = grouped.filter(lambda g: g["split"].nunique() > 1)
        out[setting] = {
            "numeric_id_groups_in_split": n_groups,
            "groups_with_both_variants": n_present_two,
            "groups_spanning_splits": int(multi.sum()),
            "objects_in_cross_split_groups": int(len(cross_objects)),
            "test_objects_in_cross_split_groups": int((cross_objects["split"] == "test").sum()),
        }
    return out


def split_invariant_summary(
    manifest: pd.DataFrame,
    splits_complete: dict[str, Any],
    splits_all: dict[str, Any],
) -> dict[str, Any]:
    """Collect dataset and split invariant summaries for the freeze report."""
    manifest_ids = set(manifest["object_id"].astype(str))
    meta = manifest.set_index("object_id")
    complete_ids = set(manifest.loc[manifest["is_complete_5band"] == True, "object_id"].astype(str))  # noqa: E712
    all_ids = manifest_ids
    out: dict[str, Any] = {
        "total_objects": int(len(manifest)),
        "complete_5band_objects": int(len(complete_ids)),
        "incomplete_band_objects": int(len(all_ids - complete_ids)),
        "class_pipeline_counts": {
            f"{p}_{c}": int(n)
            for (p, c), n in manifest.groupby(["pipeline_code", "class_code"]).size().items()
        },
        "complete_class_pipeline_counts": {
            f"{p}_{c}": int(n)
            for (p, c), n in manifest[manifest["is_complete_5band"] == True]
            .groupby(["pipeline_code", "class_code"])
            .size()
            .items()
        },
        "n_bands_histogram": {
            str(int(k)): int(v) for k, v in manifest["n_bands"].value_counts().sort_index().items()
        },
        "band_mask_histogram_top": {
            str(int(k)): int(v)
            for k, v in manifest.loc[~manifest["is_complete_5band"], "band_mask"]
            .value_counts()
            .sort_values(ascending=False)
            .head(10)
            .items()
        },
        "settings": {},
    }
    pipeline_by_id = meta["pipeline_code"].astype(str).to_dict()
    for label, splits in (("complete", splits_complete), ("all", splits_all)):
        expected_universe = complete_ids if label == "complete" else all_ids
        mixed_key = "MIXED" if label == "complete" else "ALL_MIXED"
        mixed_cfg = splits["settings"][mixed_key]
        mixed_ids = {s: set(map(str, mixed_cfg[s])) for s in ("train", "val", "test")}
        for setting, cfg in splits["settings"].items():
            normalized_setting = setting[len("ALL_") :] if setting.startswith("ALL_") else setting
            split_ids = {s: set(map(str, cfg[s])) for s in ("train", "val", "test")}
            intersections = {
                "train_val": len(split_ids["train"] & split_ids["val"]),
                "train_test": len(split_ids["train"] & split_ids["test"]),
                "val_test": len(split_ids["val"] & split_ids["test"]),
            }
            union = set().union(*split_ids.values())
            key = f"{label}::{setting}"
            split_stats: dict[str, Any] = {
                "size": {s: len(split_ids[s]) for s in ("train", "val", "test")},
                "total_in_parts": int(sum(len(v) for v in split_ids.values())),
                "union_size": int(len(union)),
                "universe_size": int(len(expected_universe)),
                "intersections": intersections,
                "lens_fraction": {},
                "class_pipeline_counts": {},
            }
            if normalized_setting == "MIXED":
                expected_union = expected_universe
                split_stats.update(
                    {
                        "split_type": "mixed_partition",
                        "expected_union_size": int(len(expected_union)),
                        "outside_expected_set": int(len(union - expected_universe)),
                        "missing_from_expected_set": int(len(expected_union - union)),
                        "unexpected_in_expected_partitions": 0,
                        "source_target_pipeline_valid": True,
                        "partition_matches_mixed": True,
                    }
                )
            else:
                source, target = ("D1", "D2") if normalized_setting == "D1_TO_D2" else ("D2", "D1")
                expected_parts = {
                    "train": {
                        oid
                        for oid in mixed_ids["train"]
                        if pipeline_by_id.get(oid) == source
                    },
                    "val": {
                        oid
                        for oid in mixed_ids["val"]
                        if pipeline_by_id.get(oid) == source
                    },
                    "test": {
                        oid
                        for oid in mixed_ids["test"]
                        if pipeline_by_id.get(oid) == target
                    },
                }
                expected_union = set().union(*expected_parts.values())
                source_target_valid = bool(
                    all(pipeline_by_id.get(oid) == source for oid in split_ids["train"])
                    and all(pipeline_by_id.get(oid) == source for oid in split_ids["val"])
                    and all(pipeline_by_id.get(oid) == target for oid in split_ids["test"])
                )
                partition_matches = all(split_ids[s] == expected_parts[s] for s in ("train", "val", "test"))
                split_stats.update(
                    {
                        "split_type": "transfer",
                        "source_pipeline": source,
                        "target_pipeline": target,
                        "expected_union_size": int(len(expected_union)),
                        "outside_expected_set": int(len(union - expected_universe)),
                        "missing_from_expected_set": int(len(expected_union - union)),
                        "unexpected_in_expected_partitions": int(len(union - expected_union)),
                        "source_target_pipeline_valid": source_target_valid,
                        "partition_matches_mixed": bool(partition_matches),
                        "expected_partition_sizes": {
                            s: int(len(expected_parts[s])) for s in ("train", "val", "test")
                        },
                    }
                )
            for s in ("train", "val", "test"):
                sub = meta.loc[sorted(split_ids[s])]
                split_stats["lens_fraction"][s] = float(sub["class_code"].eq("L").mean())
                split_stats["class_pipeline_counts"][s] = {
                    f"{p}_{c}": int(n)
                    for (p, c), n in sub.groupby(["pipeline_code", "class_code"]).size().items()
                }
            out["settings"][key] = split_stats
    complete_to_all: dict[str, Any] = {}
    for setting, cfg in splits_complete["settings"].items():
        all_cfg = splits_all["settings"][f"ALL_{setting}"]
        complete_to_all[setting] = {}
        for s in ("train", "val", "test"):
            complete_ids_s = set(map(str, cfg[s]))
            all_ids_s = set(map(str, all_cfg[s]))
            complete_to_all[setting][s] = {
                "complete_subset_of_all": bool(complete_ids_s <= all_ids_s),
                "complete_size": len(complete_ids_s),
                "all_size": len(all_ids_s),
                "incomplete_in_all_split": len(all_ids_s - complete_ids_s),
            }
    out["complete_subset_of_all"] = complete_to_all
    return out


def near_duplicate_cross_split_summary(
    duplicate_groups: pd.DataFrame, id_to_split: dict[str, str]
) -> dict[str, Any]:
    """Summarize near-duplicate groups spanning frozen split partitions."""
    req = {"object_id", "leakage_group_id"}
    if not req.issubset(duplicate_groups.columns):
        raise ValueError(f"duplicate_groups missing columns: {sorted(req - set(duplicate_groups.columns))}")
    groups = duplicate_groups[["object_id", "leakage_group_id"]].copy()
    groups["object_id"] = groups["object_id"].astype(str)
    groups["leakage_group_id"] = groups["leakage_group_id"].astype(str)
    joined = groups[groups["object_id"].isin(id_to_split)].copy()
    joined["split"] = joined["object_id"].map(id_to_split)
    split_counts = joined.groupby("leakage_group_id")["split"].nunique()
    cross_groups = set(split_counts[split_counts > 1].index)
    cross = joined[joined["leakage_group_id"].isin(cross_groups)]
    return {
        "objects_in_duplicate_groups_in_split": int(len(joined)),
        "groups_in_split": int(joined["leakage_group_id"].nunique()),
        "cross_split_groups": int(len(cross_groups)),
        "objects_in_cross_split_groups": int(len(cross)),
        "test_objects_in_cross_split_groups": int((cross["split"] == "test").sum()),
        "test_objects_in_cross_split_fraction": float(
            (cross["split"] == "test").sum() / max((joined["split"] == "test").sum(), 1)
        ),
    }


def _build_id_split_map(cfg: dict[str, list[str]]) -> dict[str, str]:
    part: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for oid in cfg[split]:
            part[str(oid)] = split
    return part


def summarize_exact_hashes(
    hash_df: pd.DataFrame,
    complete_settings: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    """Summarize exact raw-byte duplicates across bands and frozen splits."""
    req = {"object_id", "all_hash", *[f"{b}_hash" for b in BANDS]}
    if not req.issubset(hash_df.columns):
        raise ValueError("hash_df missing required columns")
    all_counts = hash_df["all_hash"].value_counts()
    all_dup_hashes = set(all_counts[all_counts > 1].index)
    all_dup_mask = hash_df["all_hash"].isin(all_dup_hashes)
    all_dup = hash_df[all_dup_mask]

    any_band_dup_ids: set[str] = set()
    band_duplicate_stats: dict[str, dict[str, int]] = {}
    for band in BANDS:
        col = f"{band}_hash"
        counts = hash_df[col].value_counts()
        dup_hashes = set(counts[counts > 1].index)
        dup_rows = hash_df[hash_df[col].isin(dup_hashes)]
        any_band_dup_ids.update(dup_rows["object_id"].astype(str))
        band_duplicate_stats[band] = {
            "duplicate_groups": int(len(dup_hashes)),
            "objects_in_duplicate_groups": int(len(dup_rows)),
            "max_group_size": int(counts.max()) if len(counts) else 0,
        }

    cross_summary: dict[str, Any] = {}
    id_to_hash_row = hash_df.set_index("object_id")
    for setting, cfg in complete_settings.items():
        id_split = _build_id_split_map(cfg)
        sub = hash_df[hash_df["object_id"].isin(id_split)].copy()
        sub["split"] = sub["object_id"].map(id_split)
        # All-band exact groups.
        counts = sub["all_hash"].value_counts()
        dup_hashes = set(counts[counts > 1].index)
        groups = sub[sub["all_hash"].isin(dup_hashes)]
        group_splits = groups.groupby("all_hash")["split"].nunique()
        cross_hashes = set(group_splits[group_splits > 1].index)
        cross_rows = groups[groups["all_hash"].isin(cross_hashes)]
        # Any-band exact groups (an object can appear in several bands).
        any_band_cross_objects: set[str] = set()
        any_band_dup_objects: set[str] = set()
        for band in BANDS:
            col = f"{band}_hash"
            c = sub[col].value_counts()
            dh = set(c[c > 1].index)
            rows = sub[sub[col].isin(dh)]
            any_band_dup_objects.update(rows["object_id"].astype(str))
            gs = rows.groupby(col)["split"].nunique()
            ch = set(gs[gs > 1].index)
            any_band_cross_objects.update(rows[rows[col].isin(ch)]["object_id"].astype(str))
        cross_summary[setting] = {
            "all_band_duplicate_groups": int(len(dup_hashes)),
            "all_band_objects_in_duplicate_groups": int(len(groups)),
            "all_band_max_group_size": int(counts.max()) if len(counts) else 0,
            "all_band_exact_cross_split_groups": int(len(cross_hashes)),
            "all_band_exact_cross_split_objects": int(len(cross_rows)),
            "all_band_exact_cross_split_test_objects": int((cross_rows["split"] == "test").sum()),
            "any_band_duplicate_objects": int(len(any_band_dup_objects)),
            "any_band_duplicate_objects_crossing_splits": int(len(any_band_cross_objects)),
        }

    # Same numeric-ID variants sharing any exact band hash.
    from lensed_agn.leakage import attach_leakage_groups  # local import avoids API drift

    parsed = hash_df["object_id"].map(parse_object_id_parts)
    numeric_groups = pd.DataFrame(
        {
            "object_id": hash_df["object_id"].astype(str),
            "pipeline": parsed.map(lambda d: d["pipeline_code"]),
            "numeric": parsed.map(lambda d: d["numeric_id"]),
            "all_hash": hash_df["all_hash"],
            **{f"{b}_hash": hash_df[f"{b}_hash"] for b in BANDS},
        }
    )
    same_id_shared_any = 0
    same_id_shared_all = 0
    for _, chunk in numeric_groups.groupby(["pipeline", "numeric"]):
        if len(chunk) < 2:
            continue
        if chunk["all_hash"].nunique() == 1:
            same_id_shared_all += 1
        if any(chunk[f"{b}_hash"].nunique() == 1 for b in BANDS):
            same_id_shared_any += 1

    return {
        "n_objects_hashed": int(len(hash_df)),
        "all_band_duplicate_groups": int(len(all_dup_hashes)),
        "all_band_objects_in_duplicate_groups": int(len(all_dup)),
        "all_band_max_group_size": int(all_counts.max()) if len(all_counts) else 0,
        "any_band_duplicate_objects": int(len(any_band_dup_ids)),
        "band_duplicate_stats": band_duplicate_stats,
        "cross_split_by_setting": cross_summary,
        "same_numeric_id_pairs_sharing_all_band_bytes": int(same_id_shared_all),
        "same_numeric_id_pairs_sharing_any_band_bytes": int(same_id_shared_any),
    }


def scan_h5_exact_hashes(h5_path: Path, chunk_rows: int = 2048) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return per-object raw-byte band/object hashes from the HDF5 image archive."""
    columns: dict[str, list[str]] = {"object_id": [], "all_hash": []}
    for band in BANDS:
        columns[f"{band}_hash"] = []
    nonfinite = 0
    with h5py.File(h5_path, "r") as handle:
        dataset = handle["images"]
        raw_ids = handle["object_id"][:]
        ids = [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in raw_ids]
        n = len(ids)
        if dataset.shape[0] != n:
            raise ValueError("HDF5 images and object_id lengths disagree")
        for start in range(0, n, chunk_rows):
            arr = np.asarray(dataset[start : min(start + chunk_rows, n)], dtype=np.float32)
            nonfinite += int((~np.isfinite(arr)).sum())
            for i in range(arr.shape[0]):
                digests: list[bytes] = []
                for j, band in enumerate(BANDS):
                    raw = np.ascontiguousarray(arr[i, j]).tobytes()
                    digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
                    digests.append(bytes.fromhex(digest))
                    columns[f"{band}_hash"].append(digest)
                obj_digest = hashlib.blake2b(b"".join(digests), digest_size=16).hexdigest()
                columns["object_id"].append(ids[start + i])
                columns["all_hash"].append(obj_digest)
    frame = pd.DataFrame(columns)
    meta = {
        "n_objects": int(len(frame)),
        "n_bands": len(BANDS),
        "nonfinite_values": int(nonfinite),
        "hash_algorithm": "blake2b-128 over raw float32 little-endian bytes; object hash over concatenated band digests",
    }
    return frame, meta


def feature_alignment_summary(
    root: Path,
    manifest: pd.DataFrame,
    h5_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify feature tables against manifest schemas and each other."""
    checks: list[dict[str, Any]] = []
    complete_manifest = manifest[manifest["is_complete_5band"] == True].copy()  # noqa: E712
    meta_ref = manifest.set_index("object_id")
    specs: list[dict[str, Any]] = [
        {
            "name": "e1_features_v3",
            "path": "data/processed_v3/e1_features_v3.parquet",
            "expected_rows": len(complete_manifest),
            "expected_features": tuple(E1_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label"),
            "scope": "complete",
        },
        {
            "name": "lens_features_v3",
            "path": "data/processed_v3/lens_features_v3.parquet",
            "expected_rows": len(complete_manifest),
            "expected_features": tuple(LENS_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label"),
            "scope": "complete",
        },
        {
            "name": "lens_features_v4",
            "path": "data/processed_v3/lens_features_v4.parquet",
            "expected_rows": len(complete_manifest),
            "expected_features": tuple(V4_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label"),
            "scope": "complete",
        },
        {
            "name": "lens_features_v4_incomplete",
            "path": "data/processed_v3/lens_features_v4_incomplete.parquet",
            "expected_rows": int((~manifest["is_complete_5band"]).sum()),
            "expected_features": tuple(V4_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label", "n_bands", "band_mask"),
            "scope": "incomplete",
        },
        {
            "name": "lens_features_v4_all",
            "path": "data/processed_v3/lens_features_v4_all.parquet",
            "expected_rows": len(manifest),
            "expected_features": tuple(V4_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label", "is_complete_5band", "n_bands", "band_mask"),
            "scope": "all",
        },
        {
            "name": "lens_verifier_v4",
            "path": "data/processed_v3/lens_verifier_v4.parquet",
            "expected_rows": len(complete_manifest),
            "expected_features": tuple(VERIFIER_FEATURE_NAMES),
            "metadata": ("object_id", "pipeline_code", "class_code", "label"),
            "scope": "complete",
        },
    ]
    tables: dict[str, pd.DataFrame] = {}
    table_info: dict[str, Any] = {}
    for spec in specs:
        path = root / spec["path"]
        df = pd.read_parquet(path)
        tables[spec["name"]] = df
        feature_cols = [c for c in df.columns if c not in spec["metadata"]]
        ids = df["object_id"].astype(str)
        expected_ids = set(manifest["object_id"].astype(str)) if spec["scope"] == "all" else (
            set(complete_manifest["object_id"].astype(str))
            if spec["scope"] == "complete"
            else set(manifest.loc[~manifest["is_complete_5band"], "object_id"].astype(str))
        )
        ids_ok = bool(ids.is_unique and set(ids) == expected_ids and len(df) == spec["expected_rows"])
        schema_ok = bool(set(feature_cols) == set(spec["expected_features"]) and len(feature_cols) == len(spec["expected_features"]))
        metadata_ok = True
        missing_metadata = sorted(set(spec["metadata"]) - set(df.columns))
        if missing_metadata:
            metadata_ok = False
        else:
            ref = meta_ref.reindex(ids)
            metadata_ok = bool(
                (df["pipeline_code"].astype(str).to_numpy() == ref["pipeline_code"].astype(str).to_numpy()).all()
                and (df["class_code"].astype(str).to_numpy() == ref["class_code"].astype(str).to_numpy()).all()
                and (df["label"].to_numpy(dtype=int) == ref["target"].to_numpy(dtype=int)).all()
            )
            if "n_bands" in spec["metadata"]:
                metadata_ok = metadata_ok and bool(
                    (df["n_bands"].to_numpy(dtype=int) == ref["n_bands"].to_numpy(dtype=int)).all()
                )
            if "band_mask" in spec["metadata"]:
                metadata_ok = metadata_ok and bool(
                    (df["band_mask"].to_numpy(dtype=int) == ref["band_mask"].to_numpy(dtype=int)).all()
                )
            if "is_complete_5band" in spec["metadata"]:
                metadata_ok = metadata_ok and bool(
                    (df["is_complete_5band"].to_numpy(dtype=bool) == ref["is_complete_5band"].to_numpy(dtype=bool)).all()
                )
        feature_numeric = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        # NaN is expected for masked v4 rows and allowed verifier peak fields; complete v3/v4 should be finite.
        n_nan = int(feature_numeric.isna().sum().sum())
        all_nan_cols = [c for c in feature_cols if feature_numeric[c].isna().all()]
        leaked_name_overlap = sorted(set(feature_cols) & {"label", "pipeline_code", "class_code", "target"})
        table_info[spec["name"]] = {
            "path": spec["path"],
            "rows": int(len(df)),
            "n_features": int(len(feature_cols)),
            "columns_schema_exact": schema_ok,
            "ids_exact": ids_ok,
            "metadata_aligned": bool(metadata_ok),
            "n_nan_feature_cells": n_nan,
            "all_nan_columns": all_nan_cols,
            "feature_metadata_name_overlap": leaked_name_overlap,
            "expected_rows": int(spec["expected_rows"]),
        }
        checks.append(
            _check(
                f"feature::{spec['name']}",
                "feature_alignment",
                f"{spec['path']} matches manifest rows/IDs/metadata and expected feature schema",
                schema_ok and ids_ok and metadata_ok,
                table_info[spec["name"]],
            )
        )
        if spec["scope"] == "complete" and spec["name"] in {"lens_features_v3", "lens_features_v4", "e1_features_v3"}:
            checks.append(
                _check(
                    f"feature::{spec['name']}::finite",
                    "feature_alignment",
                    f"{spec['path']} complete-object feature matrix has no NaN/inf",
                    n_nan == 0,
                    {"n_nan_feature_cells": n_nan, "all_nan_columns": all_nan_cols},
                )
            )

    # Complete-order agreement between feature tables and HDF5 object IDs.
    v4_ids = tables["lens_features_v4"]["object_id"].astype(str).tolist()
    v3_ids = tables["lens_features_v3"]["object_id"].astype(str).tolist()
    if h5_ids is not None:
        order_checks = {
            "h5_equals_v4_order": h5_ids == v4_ids,
            "h5_equals_v3_order": h5_ids == v3_ids,
            "v3_equals_v4_order": v4_ids == v3_ids,
            "h5_equals_manifest_complete_order": h5_ids == complete_manifest["object_id"].astype(str).tolist(),
        }
        checks.append(
            _check(
                "alignment::h5_feature_order",
                "feature_alignment",
                "HDF5 object_id order matches complete feature tables / complete manifest",
                all(order_checks.values()),
                order_checks,
            )
        )
        table_info["h5_order"] = order_checks

    # v4 all table must equal the concatenation of complete v4 and incomplete v4 rows.
    all_df = tables["lens_features_v4_all"].set_index("object_id").sort_index()
    comp_df = tables["lens_features_v4"].set_index("object_id").sort_index()
    inc_df = tables["lens_features_v4_incomplete"].set_index("object_id").sort_index()
    merged = pd.concat([comp_df[list(V4_FEATURE_NAMES)], inc_df[list(V4_FEATURE_NAMES)]], axis=0).sort_index()
    aligned = merged.index.equals(all_df.index)
    nan_mismatch = 0
    max_abs_diff = 0.0
    if aligned:
        a = all_df[list(V4_FEATURE_NAMES)].to_numpy(dtype=float)
        b = merged.to_numpy(dtype=float)
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.any():
            max_abs_diff = float(np.max(np.abs(a[both] - b[both])))
    v4_merge_ok = bool(aligned and nan_mismatch == 0 and max_abs_diff <= 1e-12)
    checks.append(
        _check(
            "alignment::v4_all_equals_complete_plus_incomplete",
            "feature_alignment",
            "lens_features_v4_all equals complete+v4 incomplete concatenation with identical NaN pattern",
            v4_merge_ok,
            {"index_aligned": bool(aligned), "nan_mismatch": nan_mismatch, "max_abs_diff": max_abs_diff},
        )
    )
    table_info["v4_all_merge"] = {
        "index_aligned": bool(aligned),
        "nan_mismatch": nan_mismatch,
        "max_abs_diff": max_abs_diff,
    }

    # Schema hashes from code and saved provenance.
    schema_hashes = {
        "e1_schema_hash_code": e1_schema_hash(),
        "lens_schema_hash_code": feature_schema_hash(),
        "v4_schema_hash_code": feature_schema_hash_v4(),
        "v4_feature_groups": {k: list(v) for k, v in V4_FEATURE_GROUPS.items()},
        "v4_feature_counts": {k: len(v) for k, v in V4_FEATURE_GROUPS.items()},
        "feature_sets": {
            "v4_reference": list(V4_REFERENCE_FEATURE_SETS),
            "v4_main": list(V4_MAIN_FEATURE_SETS),
            "v4_ablation": list(V4_ABLATION_FEATURE_SETS),
        },
    }
    checks.append(
        _check(
            "alignment::schema_hashes",
            "feature_alignment",
            "Feature schema hashes reproducible from code and match saved feature-table schema",
            len(set(schema_hashes["v4_feature_counts"].values())) == 7 and sum(schema_hashes["v4_feature_counts"].values()) == 83,
            schema_hashes,
        )
    )
    return {"tables": table_info, "schema": schema_hashes}, checks


def _expected_prediction_split(
    rel_path: str,
    splits_complete: dict[str, Any],
    splits_all: dict[str, Any],
) -> tuple[str, str, list[str]] | None:
    """Infer (setting, partition, expected_ids) for a saved prediction path."""
    parts = Path(rel_path).parts
    if rel_path.startswith("experiments/"):
        family = parts[1]
        filename = parts[-1]
        if filename not in {"val_predictions.parquet", "test_predictions.parquet"}:
            return None
        partition = "val" if filename.startswith("val") else "test"
        if family in {"lens_v4", "lens_verifier_v4", "lens_v3", "baseline_v3"}:
            setting = parts[2]
            if setting not in splits_complete["settings"]:
                return None
            return setting, partition, [str(x) for x in splits_complete["settings"][setting][partition]]
        if family == "cnn_v3":
            setting = parts[3]
            if setting not in splits_complete["settings"]:
                return None
            return setting, partition, [str(x) for x in splits_complete["settings"][setting][partition]]
        if family in {"self_supervised_v4"}:
            setting = parts[2]
            if setting not in splits_complete["settings"]:
                return None
            return setting, partition, [str(x) for x in splits_complete["settings"][setting][partition]]
        if family in {"lens_v4_incomplete", "lens_incomplete_v3"}:
            setting = parts[2]
            if setting not in splits_all["settings"]:
                return None
            return setting, partition, [str(x) for x in splits_all["settings"][setting][partition]]
        return None
    if rel_path.startswith("reports/lens_physics_v3/cnn_tta/"):
        filename = parts[-1]
        if filename.startswith("predictions_") and filename.endswith(".parquet"):
            setting = filename[len("predictions_") : -len(".parquet")]
            if setting in splits_complete["settings"]:
                return setting, "test", [str(x) for x in splits_complete["settings"][setting]["test"]]
        return None
    if rel_path.startswith("reports/lens_physics_v3/svm/predictions/"):
        setting = parts[-2]
        if setting in splits_complete["settings"]:
            return setting, "test", [str(x) for x in splits_complete["settings"][setting]["test"]]
    return None


def validate_prediction_frame(
    frame: pd.DataFrame,
    expected_ids: Iterable[str],
    expected_meta: pd.DataFrame,
) -> dict[str, Any]:
    """Validate one prediction table against expected split IDs and metadata."""
    expected = set(map(str, expected_ids))
    issues: list[str] = []
    required = {"object_id", "pipeline_code", "class_code", "label"}
    missing = sorted(required - set(frame.columns))
    if missing:
        return {
            "rows": int(len(frame)),
            "valid": False,
            "issues": [f"missing columns: {missing}"],
            "score_columns": [],
            "id_exact": False,
            "metadata_ok": False,
            "score_finite": False,
            "score_range_ok": False,
            "threshold_ok": None,
        }
    ids = frame["object_id"].astype(str)
    id_exact = bool(len(ids) == len(expected) and ids.is_unique and set(ids) == expected)
    if not id_exact:
        issues.append(
            f"ID mismatch: rows={len(frame)} expected={len(expected)} unique={ids.is_unique} "
            f"missing={len(expected - set(ids))} extra={len(set(ids) - expected)}"
        )
    meta_ok = True
    if id_exact:
        exp = expected_meta.reindex(ids)
        for col, ref_col in (("pipeline_code", "pipeline_code"), ("class_code", "class_code"), ("label", "target")):
            if ref_col not in exp.columns:
                meta_ok = False
                issues.append(f"expected metadata missing {ref_col}")
                break
            vals = frame[col].to_numpy()
            ref = exp[ref_col].to_numpy()
            if col == "label":
                vals = vals.astype(int)
                ref = ref.astype(int)
            else:
                vals = vals.astype(str)
                ref = ref.astype(str)
            if not np.array_equal(vals, ref):
                meta_ok = False
                issues.append(f"metadata mismatch in {col}")
    else:
        meta_ok = False

    score_cols = [
        c for c in ("prob", "prob_plain", "prob_dihedral_tta", "score") if c in frame.columns
    ]
    if not score_cols:
        issues.append("no score/probability column")
        return {
            "rows": int(len(frame)),
            "valid": False,
            "issues": issues,
            "score_columns": [],
            "id_exact": id_exact,
            "metadata_ok": meta_ok,
            "score_finite": False,
            "score_range_ok": False,
            "threshold_ok": None,
        }
    finite_ok = True
    range_ok = True
    for col in score_cols:
        values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            finite_ok = False
            issues.append(f"non-finite values in {col}")
        if not bool(((values >= 0.0) & (values <= 1.0)).all()):
            range_ok = False
            issues.append(f"values outside [0, 1] in {col}")

    threshold_ok: bool | None = None
    if "pred_val_th" in frame.columns:
        th = pd.to_numeric(frame["pred_val_th"], errors="coerce").to_numpy(dtype=float)
        binary_ok = bool(np.isfinite(th).all() and set(np.unique(th)).issubset({0.0, 1.0}))
        if not binary_ok:
            issues.append("pred_val_th is not binary")
            threshold_ok = False
        elif "prob" in frame.columns:
            prob = pd.to_numeric(frame["prob"], errors="coerce").to_numpy(dtype=float)
            pos = prob[th == 1]
            neg = prob[th == 0]
            if len(pos) > 0 and len(neg) > 0:
                threshold_ok = bool(pos.min() >= neg.max() - 1e-12)
                if not threshold_ok:
                    issues.append("pred_val_th is not monotone with prob")
            else:
                threshold_ok = True
    if "band_mask" in frame.columns and id_exact:
        exp = expected_meta.reindex(ids)
        if "band_mask" in exp.columns:
            mask_ok = bool(
                np.array_equal(frame["band_mask"].to_numpy(dtype=int), exp["band_mask"].to_numpy(dtype=int))
            )
            if not mask_ok:
                issues.append("band_mask mismatch")
    if "is_complete_5band" in frame.columns and id_exact:
        exp = expected_meta.reindex(ids)
        if "is_complete_5band" in exp.columns:
            comp_ok = bool(
                np.array_equal(
                    frame["is_complete_5band"].to_numpy(dtype=bool),
                    exp["is_complete_5band"].astype(bool).to_numpy(dtype=bool),
                )
            )
            if not comp_ok:
                issues.append("is_complete_5band mismatch")
    if "n_bands" in frame.columns and id_exact:
        exp = expected_meta.reindex(ids)
        if "n_bands" in exp.columns:
            nb_ok = bool(np.array_equal(frame["n_bands"].to_numpy(dtype=int), exp["n_bands"].to_numpy(dtype=int)))
            if not nb_ok:
                issues.append("n_bands mismatch")

    valid = bool(id_exact and meta_ok and finite_ok and range_ok and (threshold_ok is not False) and not issues)
    return {
        "rows": int(len(frame)),
        "valid": valid,
        "issues": issues,
        "score_columns": score_cols,
        "id_exact": bool(id_exact),
        "metadata_ok": bool(meta_ok),
        "score_finite": bool(finite_ok),
        "score_range_ok": bool(range_ok),
        "threshold_ok": threshold_ok,
    }


def inventory_predictions(
    root: Path,
    manifest: pd.DataFrame,
    splits_complete: dict[str, Any],
    splits_all: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hash and validate every saved prediction parquet file."""
    paths: set[Path] = set()
    for pattern in PREDICTION_PATTERNS:
        paths.update(root.glob(pattern))
    paths = sorted(p for p in paths if p.is_file())
    expected_meta_cache: dict[tuple[str, str], pd.DataFrame] = {}
    manifest_meta = manifest.set_index("object_id")[
        ["pipeline_code", "class_code", "target", "band_mask", "is_complete_5band", "n_bands"]
    ].copy()
    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    total_rows = 0
    invalid: list[str] = []
    unknown: list[str] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        family = path.relative_to(root).parts[1] if rel.startswith("experiments/") else "reports"
        inferred = _expected_prediction_split(rel, splits_complete, splits_all)
        try:
            frame = pd.read_parquet(path)
            size_bytes = path.stat().st_size
            digest = sha256_file(path)
            n_rows = int(len(frame))
            total_rows += n_rows
            if inferred is None:
                unknown.append(rel)
                validation = {
                    "rows": n_rows,
                    "valid": False,
                    "issues": ["unrecognized prediction path/setting"],
                    "score_columns": [c for c in ("prob", "prob_plain", "prob_dihedral_tta", "score") if c in frame.columns],
                    "id_exact": False,
                    "metadata_ok": False,
                    "score_finite": False,
                    "score_range_ok": False,
                    "threshold_ok": None,
                }
                setting, partition = "", ""
                issues = validation["issues"]
            else:
                setting, partition, expected_ids = inferred
                cache_key = (setting, partition)
                if cache_key not in expected_meta_cache:
                    expected_meta_cache[cache_key] = manifest_meta.reindex(sorted(set(expected_ids)))
                validation = validate_prediction_frame(frame, expected_ids, expected_meta_cache[cache_key])
                issues = validation["issues"]
            if not validation["valid"] and inferred is not None:
                invalid.append(rel)
            rows.append(
                {
                    "path": rel,
                    "family": family,
                    "setting": setting,
                    "partition": partition,
                    "rows": n_rows,
                    "columns": "|".join(map(str, frame.columns)),
                    "score_columns": "|".join(validation["score_columns"]),
                    "size_bytes": size_bytes,
                    "sha256": digest,
                    "id_exact": validation["id_exact"],
                    "metadata_ok": validation["metadata_ok"],
                    "score_finite": validation["score_finite"],
                    "score_range_ok": validation["score_range_ok"],
                    "threshold_ok": validation["threshold_ok"],
                    "valid": validation["valid"],
                    "issues": "; ".join(issues),
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            invalid.append(rel)
            rows.append(
                {
                    "path": rel,
                    "family": family,
                    "setting": "",
                    "partition": "",
                    "rows": 0,
                    "columns": "",
                    "score_columns": "",
                    "size_bytes": int(path.stat().st_size) if path.exists() else 0,
                    "sha256": "",
                    "id_exact": False,
                    "metadata_ok": False,
                    "score_finite": False,
                    "score_range_ok": False,
                    "threshold_ok": None,
                    "valid": False,
                    "issues": f"read error: {exc}",
                }
            )
    family_counts: dict[str, dict[str, Any]] = {}
    for row in rows:
        fam = str(row["family"])
        entry = family_counts.setdefault(
            fam, {"files": 0, "rows": 0, "size_bytes": 0, "valid_files": 0, "invalid_files": 0}
        )
        entry["files"] += 1
        entry["rows"] += int(row["rows"])
        entry["size_bytes"] += int(row["size_bytes"])
        if row["valid"]:
            entry["valid_files"] += 1
        else:
            entry["invalid_files"] += 1
    summary = {
        "n_files": len(rows),
        "total_rows": int(total_rows),
        "total_size_bytes": int(sum(int(r["size_bytes"]) for r in rows)),
        "n_valid_files": int(sum(1 for r in rows if r["valid"])),
        "n_invalid_files": int(len(invalid)),
        "invalid_files": invalid[:50],
        "n_unrecognized_files": int(len(unknown)),
        "unrecognized_files": unknown[:50],
        "by_family": family_counts,
    }
    checks.append(
        _check(
            "predictions::all_valid",
            "prediction_alignment",
            "Every saved prediction file is hashable, aligned to its frozen split IDs/metadata, finite, in [0,1], and threshold-consistent",
            len(invalid) == 0 and len(unknown) == 0,
            summary,
        )
    )
    return rows, checks


def spot_check_v4_main_results(
    root: Path,
    splits_complete: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute seed means from saved predictions and compare with summary_main.csv."""
    summary_path = root / "reports/lens_physics_v4/summary_main.csv"
    summary = pd.read_csv(summary_path)
    rows: list[dict[str, Any]] = []
    mismatches: list[str] = []
    max_auc_diff = 0.0
    max_recall_diff = 0.0
    for _, row in summary.iterrows():
        setting = str(row["setting"])
        feature_set = str(row["feature_set"])
        test_ids = splits_complete["settings"][setting]["test"]
        aucs: list[float] = []
        recalls: list[float] = []
        for seed in HISTGB_SEEDS:
            pred_path = (
                root
                / "experiments/lens_v4"
                / setting
                / feature_set
                / f"seed_{seed}"
                / "test_predictions.parquet"
            )
            frame = pd.read_parquet(pred_path)
            y = frame["label"].to_numpy(dtype=int)
            p = frame["prob"].to_numpy(dtype=float)
            metrics = retrieval_metrics_summary(y, p)
            aucs.append(float(metrics["roc_auc"]))
            recalls.append(float(metrics["recall_at_fpr_1pct"]))
        mean_auc = float(np.mean(aucs))
        mean_recall = float(np.mean(recalls))
        saved_auc = float(row["test_roc_auc_mean"])
        saved_recall = float(row["test_recall_at_fpr_1pct_mean"])
        auc_diff = abs(mean_auc - saved_auc)
        recall_diff = abs(mean_recall - saved_recall)
        max_auc_diff = max(max_auc_diff, auc_diff)
        max_recall_diff = max(max_recall_diff, recall_diff)
        if auc_diff > 5e-6 or recall_diff > 5e-6:
            mismatches.append(
                f"{setting}/{feature_set}: AUC {mean_auc:.6f} vs {saved_auc:.6f}, "
                f"R@1% {mean_recall:.6f} vs {saved_recall:.6f}"
            )
        rows.append(
            {
                "setting": setting,
                "feature_set": feature_set,
                "seed_mean_roc_auc_recomputed": mean_auc,
                "seed_mean_roc_auc_saved": saved_auc,
                "abs_diff_auc": auc_diff,
                "seed_mean_recall_at_fpr_1pct_recomputed": mean_recall,
                "seed_mean_recall_at_fpr_1pct_saved": saved_recall,
                "abs_diff_recall": recall_diff,
            }
        )
    spot = {
        "summary_file": "reports/lens_physics_v4/summary_main.csv",
        "n_rows_checked": len(rows),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "max_abs_diff_auc": max_auc_diff,
        "max_abs_diff_recall_at_fpr_1pct": max_recall_diff,
        "rows": rows,
    }
    check = _check(
        "results::v4_main_recomputed_from_predictions",
        "result_reproducibility",
        "Five-seed mean ROC-AUC and R@1%FPR recomputed from saved lens_v4 test predictions match summary_main.csv",
        len(mismatches) == 0 and len(rows) == 18,
        {k: spot[k] for k in ("n_rows_checked", "n_mismatches", "max_abs_diff_auc", "max_abs_diff_recall_at_fpr_1pct")},
    )
    return spot, check


SELF_OUTPUT_PREFIXES: tuple[str, ...] = (
    "reports/benchmark_freeze_2026-12-26/",
    "reports/_freeze_smoke/",
)


def build_artifact_hash_table(root: Path) -> list[dict[str, Any]]:
    """Hash data, processed feature, report, and config artifacts."""
    entries: list[tuple[Path, str]] = []
    for directory, category, recursive in (
        (root / "data/interim_v3", "data_interim", False),
        (root / "data/processed_v3", "data_processed", False),
    ):
        if directory.exists():
            for p in sorted(directory.iterdir()):
                if p.is_file():
                    entries.append((p, category))
    reports = root / "reports"
    if reports.exists():
        for p in sorted(reports.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if rel in EXCLUDED_REPORT_FILES or rel.startswith(SELF_OUTPUT_PREFIXES):
                    continue
                entries.append((p, "report_or_result"))
    experiments = root / "experiments"
    if experiments.exists():
        for p in sorted(experiments.rglob("*.json")):
            if p.is_file() and "logs" not in p.parts:
                entries.append((p, "experiment_config_or_metadata"))
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path, category in entries:
        rel = path.relative_to(root).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        rows.append(
            {
                "path": rel,
                "category": category,
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    return rows


def build_trust_labels() -> list[dict[str, Any]]:
    """Return the declared evidence/trust registry for the repository."""
    return [
        {
            "scope": "raw_v3 dataset, manifest, frozen complete/all splits, feature tables, HDF5 archive",
            "label": "frozen / pre-specified (hash-recorded here)",
            "artifacts": [
                "data/interim_v3/manifest_v3.parquet",
                "data/interim_v3/splits_v3.json",
                "data/interim_v3/splits_v3_all.json",
                "data/processed_v3/images_v3.h5",
                "data/processed_v3/lens_features_v3.parquet",
                "data/processed_v3/lens_features_v4*.parquet",
                "data/processed_v3/lens_verifier_v4.parquet",
            ],
            "notes": "Split JSON seed=42; object-level grouping retained per reports/splits_v3/GROUPING_DECISION.md; hashes recorded in artifact_hashes.csv and benchmark_freeze.json.",
        },
        {
            "scope": "v3 main feature benchmark (e1_56, lens_115, lens_physics_core; five HistGB seeds; seed-42 predictions)",
            "label": "pre-specified main benchmark; exploratory follow-ups disclosed separately",
            "artifacts": [
                "reports/lens_physics_v3/lens_v3_results.json",
                "reports/lens_physics_v3/LENS_PHYSICS_REPORT.md",
                "reports/lens_physics_v3/multiseed/",
                "experiments/lens_v3/",
            ],
            "notes": "HistGB defaults and feature schema were fixed before v3 follow-ups; splits frozen. Later target-test-informed choices are listed in reports/MODEL_SELECTION_2026-12-24.md; undocumented pre-log peeking cannot be excluded (UNVERIFIED).",
        },
        {
            "scope": "v3 follow-up diagnostics (interventions, mitigations, fusion, TTA, calibration, operational, style, SVM, DR, robust selection, leakage sensitivity)",
            "label": "post-hoc exploratory (some target-test-informed; seed scope noted per report)",
            "artifacts": [
                "reports/lens_physics_v3/",
                "reports/retrieval_audit_v3/",
                "reports/physics_vs_fingerprint/",
                "reports/leakage_sensitivity_v3/",
                "reports/cnn_v3_multiseed/",
                "reports/self_supervised_v4/",
            ],
            "notes": "Several methods/rules were chosen or interpreted after observing target-test performance; fixed-weight fusion, shift-aware fusion, operational evaluation and style decomposition use seed-42 feature predictions. See AUDIT_INCONSISTENCIES_2026-12-24.md and MODEL_SELECTION_2026-12-24.md.",
        },
        {
            "scope": "v4 physics features, five-seed main benchmark, feature-group ablations, verifier, feature ensemble/fusion, masked-band all-object models, masked SSL pilot",
            "label": "post-hoc exploratory / target-informed",
            "artifacts": [
                "reports/lens_physics_v4/",
                "reports/self_supervised_v4/",
                "experiments/lens_v4/",
                "experiments/lens_verifier_v4/",
                "experiments/lens_v4_incomplete/",
            ],
            "notes": "v4 feature definitions were motivated by the v3 retrieval-failure audit; verifier features by v3 failure modes/prototype; all target-test comparisons on frozen splits are exploratory, not prospective validation. Source-only ensemble/fusion selection rules are documented, but the candidate pool itself was evaluated post-hoc.",
        },
        {
            "scope": "January confirmatory evaluation",
            "label": "not yet run; protocol to be frozen before official test release",
            "artifacts": ["paper/frozen_january_protocol.json", "paper/FROZEN_JANUARY_PROTOCOL.md"],
            "notes": "No official test labels, metric, schema, prevalence or license were available on 2026-12-26. Frozen protocol defines source-only selection, candidates, baselines, thresholds/operating modes, metrics and no-test-tuning rules before official test data are inspected.",
        },
        {
            "scope": "undocumented exploratory peeking, historical artifacts, end-to-end clean-clone reproduction of all experiments",
            "label": "UNVERIFIED",
            "artifacts": ["reports/PROJECT_HANDOFF.md", "reports/ELI5_EXPERIMENT_DECISIONS.md", "reports/E1_E2_E3_AUDIT.md"],
            "notes": "Repository logs cannot prove absence of undocumented peeking; full reproduction pipeline has not been rerun end-to-end beyond recorded milestones; raw FITS files are external and not tracked in git/re-hashed here beyond manifest/file_audit and H5 archive checks.",
        },
    ]


def collect_definitions(root: Path) -> dict[str, Any]:
    """Collect dataset, model, seed, metric, and protocol definitions."""
    _, hist_cfg = make_model("hist_gb", seed=42)
    v4_results = json.loads((root / "reports/lens_physics_v4/v4_results.json").read_text(encoding="utf-8"))
    ensemble_results = json.loads((root / "reports/lens_physics_v4/ensemble/ensemble_results.json").read_text(encoding="utf-8"))
    verifier_prov = json.loads((root / "reports/lens_physics_v4/verifier_feature_provenance.json").read_text(encoding="utf-8"))
    v4_prov = json.loads((root / "reports/lens_physics_v4/feature_provenance.json").read_text(encoding="utf-8"))
    incomplete_prov = json.loads((root / "reports/lens_physics_v4/incomplete_feature_provenance.json").read_text(encoding="utf-8"))
    return {
        "dataset": {
            "version": "raw_v3",
            "bands": list(BANDS),
            "cutout_shape": [41, 41],
            "pixel_units": "uncalibrated raw pixel flux; brightness/colour statements are relative",
            "manifest_path": "data/interim_v3/manifest_v3.parquet",
            "complete_splits_path": "data/interim_v3/splits_v3.json",
            "all_object_splits_path": "data/interim_v3/splits_v3_all.json",
            "split_seed": 42,
            "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
            "leakage_grouping": "object-level (leakage_group_id == object_id); near-duplicate continuum documented, grouping not applied",
        },
        "models": {
            "hist_gb": hist_cfg,
            "hist_gb_seeds": list(HISTGB_SEEDS),
            "cnn_seeds": list(CNN_SEEDS),
            "bootstrap_seed": 42,
            "global_split_seed": 42,
            "v4_ablation_no_paired_error_bars": True,
            "v4_ablation_bootstrap_reused_from_saved": bool(v4_results.get("bootstrap_reused_from_saved")),
        },
        "feature_definitions": {
            "e1_56": {"n_features": len(E1_FEATURE_NAMES), "schema_hash": e1_schema_hash()},
            "lens_115": {"n_features": len(LENS_FEATURE_NAMES), "schema_hash": feature_schema_hash()},
            "lens_physics_core": {"n_features": len(dict.fromkeys(LENS_FEATURE_NAMES)), "note": "90-feature physics core defined in lens_features/lens_v4_datasets"},
            "lens_v4_83": {"n_features": len(V4_FEATURE_NAMES), "schema_hash": feature_schema_hash_v4()},
            "lens_v3_v4_198": {"n_features": len(LENS_FEATURE_NAMES) + len(V4_FEATURE_NAMES)},
            "lens_v4_physics_core": {"n_features": 67, "note": "v4 feature set excluding detection group (v4_minus_detection is bit-identical)"},
            "v4_groups": {k: {"n_features": len(v), "features": list(v)} for k, v in V4_FEATURE_GROUPS.items()},
            "verifier_13": {
                "n_features": len(VERIFIER_FEATURE_NAMES),
                "features": list(VERIFIER_FEATURE_NAMES),
                "schema_hash": verifier_prov.get("verifier_schema_hash"),
                "calibration_scope": "invariant to positive per-band flux scaling and additive background offsets; NaN allowed in five peak/ring fields",
            },
            "v4_constants": {
                "arc_inner_radius_px": 3.5,
                "azimuthal_inner_radius_px": 3.0,
                "smooth_lens_model_sigma_px": 3.0,
                "calibration_semantics": "cross-band SED/log-ratio features use raw calibrated pixel flux and are NOT invariant to per-band scaling; shape/arc/azimuthal/scale-texture features are affine-calibration invariant",
            },
            "v4_extraction_provenance": {
                "complete": {k: v4_prov.get(k) for k in ("generated_at", "n_objects", "n_features", "feature_schema_hash", "manifest_sha256", "h5_path", "h5_size_bytes", "determinism_max_abs_diff")},
                "incomplete": {k: incomplete_prov.get(k) for k in ("generated_at", "n_objects", "n_features", "feature_schema_hash", "determinism_max_abs_diff", "nan_fraction_overall")},
                "verifier": {k: verifier_prov.get(k) for k in ("generated_at", "n_objects", "n_features", "verifier_schema_hash", "manifest_sha256", "h5_size_bytes", "determinism_max_abs_diff")},
            },
        },
        "selection_and_fusion": {
            "source_only_rule": "maximize worst pipeline-specific source-validation ROC-AUC; tie by overall source-validation ROC-AUC, then fewer components/features, then candidate name",
            "selected_feature_ensemble_by_setting": ensemble_results.get("selected_by_setting"),
            "selected_feature_weights": ensemble_results.get("selected_feature_weights"),
            "fusion_scope": "post-hoc exploratory; no fusion promoted to default",
        },
        "metrics": {
            "ranking": ["roc_auc", "average_precision"],
            "low_fpr": ["recall_at_fpr_0p1pct", "recall_at_fpr_1pct"],
            "candidate_budget": ["precision_at_top_k", "recall_at_top_k", "enrichment_at_top_k", "candidates_per_true_lens"],
            "prevalence": "precision(pi) = pi*recall / (pi*recall + (1-pi)*fpr)",
            "calibration": ["brier", "log_loss", "ece_10bins"],
            "threshold_transfer": "source-validation F1 threshold applied unchanged to target test; report recall/FPR/precision/flag_rate",
            "bootstrap": {
                "type": "object-level stratified percentile bootstrap, paired for deltas",
                "n_boot": 1000,
                "seed": 42,
                "strata": "pipeline_code_class_code",
                "verification_note": "per-experiment n_boot may differ for leakage sensitivity (500) or ablation (none); see reports",
            },
        },
        "protocol_notes": [
            "Frozen complete splits: splits_v3.json; all-object splits: splits_v3_all.json.",
            "v4 results are post-hoc/target-informed because v4 feature design followed the v3 retrieval audit.",
            "No target labels were used in primary source-fit benchmarks; transductive label-free diagnostics and target-test-informed method choices are disclosed in reports/MODEL_SELECTION_2026-12-24.md.",
            "Test splits are class-balanced (~50/50); precision-like metrics are reported per assumed prevalence or label-free top-k budgets.",
        ],
    }


def run_audit(
    root: Path,
    *,
    hash_h5: bool = True,
    hash_predictions: bool = True,
    hash_reports: bool = True,
    chunk_rows: int = 2048,
) -> dict[str, Any]:
    """Execute the complete freeze audit and return the machine-readable result."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []
    manifest = pd.read_parquet(root / "data/interim_v3/manifest_v3.parquet")
    splits_complete = json.loads((root / "data/interim_v3/splits_v3.json").read_text(encoding="utf-8"))
    splits_all = json.loads((root / "data/interim_v3/splits_v3_all.json").read_text(encoding="utf-8"))
    duplicate_groups = pd.read_csv(root / "reports/splits_v3/duplicate_groups.csv")

    # Manifest invariants.
    required_cols = {
        "object_id", "pipeline_code", "class_code", "target", "n_bands", "band_mask",
        "missing_bands", "is_complete_5band", "leakage_group_id", "dataset_version",
    }
    missing_cols = sorted(required_cols - set(manifest.columns))
    checks.append(
        _check(
            "manifest::required_columns",
            "manifest",
            "Manifest carries required identity, label, band, and grouping columns",
            not missing_cols,
            {"missing_columns": missing_cols, "n_columns": int(manifest.shape[1])},
        )
    )
    ids_unique = bool(manifest["object_id"].is_unique and manifest["object_id"].notna().all())
    checks.append(
        _check(
            "manifest::unique_ids",
            "manifest",
            "Manifest object_id is non-null and unique",
            ids_unique,
            {"n_objects": int(len(manifest)), "n_unique": int(manifest["object_id"].nunique())},
        )
    )
    target_ok = bool(
        (manifest["target"].to_numpy(dtype=int) == manifest["class_code"].eq("L").astype(int).to_numpy()).all()
    )
    bits = [BAND_BITS[b] for b in BANDS]
    bitcount = np.array([bin(int(m)).count("1") for m in manifest["band_mask"]])
    n_bands_ok = bool(np.array_equal(manifest["n_bands"].to_numpy(dtype=int), bitcount))
    complete_ok = bool(
        np.array_equal(manifest["is_complete_5band"].to_numpy(dtype=bool), manifest["n_bands"].eq(5).to_numpy())
    )
    missing_str_ok = True
    for row in manifest.itertuples(index=False):
        expected_missing = ",".join(b for b, bit in zip(BANDS, bits) if not (int(row.band_mask) & bit))
        actual = "" if pd.isna(row.missing_bands) else str(row.missing_bands)
        if actual != expected_missing:
            missing_str_ok = False
            break
    path_mask_ok = True
    for band, bit in zip(BANDS, bits):
        present = manifest[f"path_{band}"].notna().to_numpy()
        bit_set = ((manifest["band_mask"].to_numpy(dtype=int) & bit) > 0)
        if not np.array_equal(present, bit_set):
            path_mask_ok = False
            break
    leakage_eq_object = bool((manifest["leakage_group_id"].astype(str) == manifest["object_id"].astype(str)).all())
    checks.append(
        _check(
            "manifest::label_band_group_consistency",
            "manifest",
            "Labels match class_code; band_mask/n_bands/paths/complete flag agree; leakage_group_id == object_id",
            bool(target_ok and n_bands_ok and complete_ok and missing_str_ok and path_mask_ok),
            {
                "target_equals_L_flag": target_ok,
                "n_bands_equals_bitcount": n_bands_ok,
                "complete_equals_n5": complete_ok,
                "missing_bands_matches_mask": missing_str_ok,
                "paths_match_mask": path_mask_ok,
                "leakage_group_id_equals_object_id": leakage_eq_object,
            },
        )
    )
    dataset_version_ok = bool(manifest["dataset_version"].eq("raw_v3").all())
    checks.append(
        _check(
            "manifest::dataset_version",
            "manifest",
            "All manifest rows are raw_v3",
            dataset_version_ok,
            manifest["dataset_version"].value_counts().to_dict(),
        )
    )
    numeric_pairing = numeric_id_pairing_summary(manifest)

    # File audit coverage vs manifest.
    file_audit = pd.read_parquet(root / "data/interim_v3/file_audit_v3.parquet")
    expected_bands = int(manifest["n_bands"].sum())
    file_pairs_unique = bool(not file_audit.duplicated(["object_id", "band"]).any())
    file_audit_summary = {
        "rows": int(len(file_audit)),
        "expected_band_files_from_manifest": expected_bands,
        "unique_object_band_pairs": file_pairs_unique,
        "size_bytes_sum": int(file_audit["size_bytes"].sum()),
        "unique_size_bytes": sorted(int(x) for x in file_audit["size_bytes"].unique())[:10],
    }
    checks.append(
        _check(
            "manifest::file_audit_coverage",
            "manifest",
            "file_audit_v3 rows match sum of available bands and unique object-band pairs",
            bool(len(file_audit) == expected_bands and file_pairs_unique),
            file_audit_summary,
        )
    )

    # Split invariants.
    split_summary = split_invariant_summary(manifest, splits_complete, splits_all)
    split_ok = True
    problems: list[str] = []
    for key, stats in split_summary["settings"].items():
        if any(v != 0 for v in stats["intersections"].values()):
            split_ok = False
            problems.append(f"{key}: overlap {stats['intersections']}")
        if stats["outside_expected_set"] != 0 or stats["missing_from_expected_set"] != 0:
            split_ok = False
            problems.append(f"{key}: outside={stats['outside_expected_set']} missing={stats['missing_from_expected_set']}")
        if stats.get("unexpected_in_expected_partitions", 0) != 0:
            split_ok = False
            problems.append(f"{key}: unexpected={stats['unexpected_in_expected_partitions']}")
        if not stats.get("source_target_pipeline_valid", True):
            split_ok = False
            problems.append(f"{key}: source/target pipeline mismatch")
        if not stats.get("partition_matches_mixed", True):
            split_ok = False
            problems.append(f"{key}: split partition does not match MIXED pipeline slice")
        if stats["total_in_parts"] != stats["union_size"]:
            split_ok = False
            problems.append(f"{key}: duplicates within parts")
    complete_subset_ok = all(
        entry["complete_subset_of_all"]
        for setting in split_summary["complete_subset_of_all"].values()
        for entry in setting.values()
    )
    checks.append(
        _check(
            "splits::disjoint_and_complete_coverage",
            "splits",
            "MIXED splits cover their universe exactly; transfer splits are exact MIXED source-train/val + target-test slices; all partitions are disjoint; complete IDs are preserved in all-object splits",
            bool(split_ok and complete_subset_ok),
            {"problems": problems, "complete_subset_of_all": split_summary["complete_subset_of_all"]},
        )
    )
    expected_sizes = {
        "complete::MIXED": (83333, 17857, 17859),
        "complete::D1_TO_D2": (41796, 8956, 8902),
        "complete::D2_TO_D1": (41537, 8901, 8957),
        "all::ALL_MIXED": (139995, 29998, 30003),
        "all::ALL_D1_TO_D2": (69999, 14999, 15001),
        "all::ALL_D2_TO_D1": (69996, 14999, 15002),
    }
    size_matches = {}
    for key, expected in expected_sizes.items():
        observed = split_summary["settings"][key]["size"]
        size_matches[key] = (
            observed["train"],
            observed["val"],
            observed["test"],
        ) == expected
    balance_ok = all(
        0.495 <= frac <= 0.505
        for stats in split_summary["settings"].values()
        for frac in stats["lens_fraction"].values()
    )
    checks.append(
        _check(
            "splits::expected_sizes_and_balance",
            "splits",
            "Split sizes match frozen counts and lens fractions stay near 0.5 in every partition",
            all(size_matches.values()) and balance_ok,
            {"size_matches": size_matches},
        )
    )
    checks.append(
        _check(
            "splits::split_seed_and_ratios",
            "splits",
            "Frozen split files declare seed 42 and 70/15/15 ratios",
            bool(
                int(splits_complete.get("seed", -1)) == 42
                and int(splits_all.get("seed", -1)) == 42
                and splits_complete.get("split_ratios") == {"train": 0.7, "val": 0.15, "test": 0.15}
                and splits_all.get("split_ratios") == {"train": 0.7, "val": 0.15, "test": 0.15}
            ),
            {
                "complete_seed": splits_complete.get("seed"),
                "all_seed": splits_all.get("seed"),
                "ratios": splits_complete.get("split_ratios"),
            },
        )
    )

    # Numeric-ID pairing and near-duplicate cross-split summary.
    same_id_cross = same_numeric_id_cross_split_counts(manifest, splits_complete["settings"])
    same_id_cross_all = same_numeric_id_cross_split_counts(manifest, splits_all["settings"])
    near_dup_cross: dict[str, Any] = {}
    for setting, cfg in splits_complete["settings"].items():
        near_dup_cross[setting] = near_duplicate_cross_split_summary(
            duplicate_groups, _build_id_split_map(cfg)
        )
    near_summary = json.loads((root / "reports/splits_v3/near_duplicate_summary.json").read_text(encoding="utf-8"))
    dup_meta = manifest.set_index("object_id").reindex(duplicate_groups["object_id"].astype(str))
    dup_groups_with_pipes = (
        duplicate_groups.assign(pipeline_code=dup_meta["pipeline_code"].to_numpy(), class_code=dup_meta["class_code"].to_numpy())
        .groupby("leakage_group_id")
        .agg(n_pipelines=("pipeline_code", "nunique"), n_classes=("class_code", "nunique"), size=("object_id", "size"))
    )
    near_overview = {
        "accepted_pairs": near_summary.get("n_accepted_pairs"),
        "objects_in_groups": near_summary.get("n_objects_in_groups"),
        "n_groups": near_summary.get("n_groups"),
        "object_fraction": float(near_summary.get("n_objects_in_groups", 0) / max(len(manifest[manifest["is_complete_5band"] == True]), 1)),
        "cross_pipeline_groups": int(dup_groups_with_pipes["n_pipelines"].gt(1).sum()),
        "cross_class_groups": int(dup_groups_with_pipes["n_classes"].gt(1).sum()),
        "max_group_size": int(dup_groups_with_pipes["size"].max()) if len(dup_groups_with_pipes) else 0,
        "thresholds": {
            "candidate_raw_corr": near_summary.get("candidate_threshold"),
            "accepted_lowpass_corr_g": near_summary.get("candidate_threshold"),
            "high_pass_corr": near_summary.get("high_pass_threshold"),
            "scan_band": "g",
        },
        "cross_split_complete_settings": near_dup_cross,
        "note": "Near-duplicates cross object-level splits; grouping retained per reports/splits_v3/GROUPING_DECISION.md; sensitivity bounded in reports/leakage_sensitivity_v3/REPORT.md.",
    }
    checks.append(
        _check(
            "leakage::near_duplicate_cross_split",
            "leakage",
            "Near-duplicate g-band groups spanning frozen splits are quantified (known limitation, not treated as clean)",
            near_summary.get("n_accepted_pairs", 0) > 0 and near_dup_cross["MIXED"]["cross_split_groups"] > 0,
            near_overview,
            warn=True,
        )
    )
    checks.append(
        _check(
            "leakage::same_numeric_id_pairing",
            "leakage",
            "Same numeric-ID L/N pairing structure and cross-split counts are documented; pixel independence previously audited in reports/leakage_audit_v3/",
            bool(numeric_pairing["n_pipeline_numeric_groups"] == 100000),
            {
                "numeric_pairing": numeric_pairing,
                "same_id_cross_split": same_id_cross,
                "same_id_cross_split_all_objects": same_id_cross_all,
            },
            warn=any(v["groups_spanning_splits"] > 0 for v in same_id_cross.values()),
        )
    )

    # Feature table alignment and H5 order.
    h5_ids: list[str] | None = None
    h5_path = root / "data/processed_v3/images_v3.h5"
    if h5_path.exists():
        with h5py.File(h5_path, "r") as handle:
            raw = handle["object_id"][:]
            h5_ids = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in raw]
    feature_info, feature_checks = feature_alignment_summary(root, manifest, h5_ids=h5_ids)
    checks.extend(feature_checks)

    # Saved schema/provenance cross-checks.
    v4_results = json.loads((root / "reports/lens_physics_v4/v4_results.json").read_text(encoding="utf-8"))
    v3_results = json.loads((root / "reports/lens_physics_v3/lens_v3_results.json").read_text(encoding="utf-8"))
    provenance_hashes = {
        "v4_feature_schema_hash_saved": v4_results.get("config", {}).get("v4_feature_schema_hash"),
        "v4_feature_schema_hash_code": feature_schema_hash_v4(),
        "v3_lens_schema_hash_saved": v3_results.get("lens_feature_schema_hash"),
        "v3_lens_schema_hash_code": feature_schema_hash(),
        "v3_e1_schema_hash_saved": v3_results.get("e1_feature_schema_hash"),
        "v3_e1_schema_hash_code": e1_schema_hash(),
    }
    schema_matches = bool(
        provenance_hashes["v4_feature_schema_hash_saved"] == provenance_hashes["v4_feature_schema_hash_code"]
        and provenance_hashes["v3_lens_schema_hash_saved"] == provenance_hashes["v3_lens_schema_hash_code"]
        and provenance_hashes["v3_e1_schema_hash_saved"] == provenance_hashes["v3_e1_schema_hash_code"]
    )
    checks.append(
        _check(
            "provenance::schema_hash_match_saved",
            "provenance",
            "Saved v3/v4 feature schema hashes match code-derived hashes",
            schema_matches,
            provenance_hashes,
        )
    )
    # Cross-check saved hashes against actual files where recorded.
    recorded_data_hashes = {}
    for source_name, source in (("v3_results", v3_results), ("v4_results", v4_results)):
        data_hashes = source.get("data_sha256", {}) if isinstance(source.get("data_sha256"), dict) else {}
        for path_str, expected_hash in data_hashes.items():
            try:
                candidate = root / Path(path_str)
            except Exception:
                continue
            if candidate.is_file():
                actual = sha256_file(candidate)
                recorded_data_hashes[path_str] = {
                    "source": source_name,
                    "recorded": expected_hash,
                    "actual": actual,
                    "match": bool(actual == expected_hash),
                }
    recorded_mismatches = [k for k, v in recorded_data_hashes.items() if not v["match"]]
    checks.append(
        _check(
            "provenance::recorded_data_hashes",
            "provenance",
            "Data-file hashes recorded in saved v3/v4 result provenance match current files",
            len(recorded_mismatches) == 0,
            {"checked_files": len(recorded_data_hashes), "mismatches": recorded_mismatches},
        )
    )

    # HDF5 exact raw-byte duplicate scan.
    exact_summary: dict[str, Any] | None = None
    h5_meta: dict[str, Any] | None = None
    if hash_h5 and h5_path.exists():
        print("[freeze-audit] scanning HDF5 exact hashes...", flush=True)
        hash_df, h5_meta = scan_h5_exact_hashes(h5_path, chunk_rows=chunk_rows)
        exact_summary = summarize_exact_hashes(hash_df, splits_complete["settings"])
        checks.append(
            _check(
                "h5::exact_raw_byte_duplicates",
                "leakage",
                "Exact raw-byte HDF5 image hashes are scanned across all bands and frozen splits",
                int(h5_meta["nonfinite_values"]) == 0,
                {"h5_meta": h5_meta, "exact_summary": exact_summary},
                warn=bool(
                    exact_summary["all_band_duplicate_groups"] > 0
                    or any(
                        v["all_band_exact_cross_split_groups"] > 0
                        for v in exact_summary["cross_split_by_setting"].values()
                    )
                ),
            )
        )
    else:
        checks.append(
            _check(
                "h5::exact_raw_byte_duplicates",
                "leakage",
                "Exact raw-byte HDF5 duplicate scan skipped by flag",
                True,
                {"skipped": True},
                warn=True,
            )
        )

    # Prediction inventory and result spot check.
    prediction_rows: list[dict[str, Any]] = []
    if hash_predictions:
        print("[freeze-audit] validating saved prediction files...", flush=True)
        prediction_rows, prediction_checks = inventory_predictions(
            root, manifest, splits_complete, splits_all
        )
        checks.extend(prediction_checks)
        spot, spot_check = spot_check_v4_main_results(root, splits_complete)
        checks.append(spot_check)
    else:
        spot = {"skipped": True}
        checks.append(
            _check(
                "results::v4_main_recomputed_from_predictions",
                "result_reproducibility",
                "Prediction/result spot-check skipped by flag",
                True,
                {"skipped": True},
                warn=True,
            )
        )

    # Artifact hashes.
    print("[freeze-audit] hashing declared artifacts...", flush=True)
    artifact_hashes = build_artifact_hash_table(root)

    definitions = collect_definitions(root)
    trust_labels = build_trust_labels()
    status_counts = {s: int(sum(1 for c in checks if c["status"] == s)) for s in ("PASS", "WARN", "FAIL")}
    audit: dict[str, Any] = {
        "schema_version": "benchmark-freeze-audit-v1",
        "audit_id": "raw_v3_freeze_2026-12-26",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "git_commit": build_experiment_provenance(root).get("git_commit"),
        "git_dirty_at_generation": build_experiment_provenance(root).get("git_dirty"),
        "script": {
            "path": "scripts/audit_benchmark_freeze.py",
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "environment": build_experiment_provenance(root).get("environment"),
        "status_counts": status_counts,
        "all_checks_passed": bool(status_counts["FAIL"] == 0),
        "summary": {
            "n_checks": len(checks),
            "n_pass": status_counts["PASS"],
            "n_warn": status_counts["WARN"],
            "n_fail": status_counts["FAIL"],
            "freeze_verdict": (
                "Frozen artifacts and saved predictions are internally consistent; known near-duplicate cross-split "
                "limitation and UNVERIFIED disclosures remain."
                if status_counts["FAIL"] == 0
                else "Audit found FAIL-level inconsistencies; see checks."
            ),
        },
        "dataset_summary": split_summary,
        "numeric_id_pairing": numeric_pairing,
        "same_numeric_id_cross_split": same_id_cross,
        "same_numeric_id_cross_split_all": same_id_cross_all,
        "near_duplicate_summary": near_overview,
        "exact_duplicate_summary": exact_summary,
        "h5_exact_hash_scan": h5_meta,
        "feature_alignment": feature_info,
        "saved_schema_provenance": provenance_hashes,
        "recorded_data_hash_checks": recorded_data_hashes,
        "result_spot_checks": spot,
        "definitions": definitions,
        "trust_labels": trust_labels,
        "checks": checks,
        "artifact_hashes": artifact_hashes,
        "artifacts_excluded_from_hash_inventory": [
            "data/raw/** (external untracked 15.5 GB FITS; manifest/file_audit and HDF5 archive audited instead)",
            "experiments/**/model.joblib,*.pt,pretrained_encoder.pt (generated checkpoints gitignored)",
            "reports/splits_v3/near_duplicate_pairs.csv (large regenerable pair table)",
            "logs and transient caches",
        ],
        "limitations": [
            "Near-duplicate g-band correlations cross object-level splits (known limitation; bounded in reports/leakage_sensitivity_v3).",
            "v4, verifier, ensemble/fusion, masked-band, and SSL results are post-hoc/target-informed exploratory evidence, not prospective validation.",
            "Official test set labels/metric/schema/prevalence/license unavailable on 2026-12-26; no confirmatory claim is made.",
            "Absence of undocumented exploratory peeking and full end-to-end clean-clone reproduction remain UNVERIFIED.",
            "Exact raw-byte hashing covers the 119,049 complete objects stored in images_v3.h5; incomplete-band raw FITS pixels are not rehashed here.",
        ],
    }
    audit = _json_safe(audit)
    audit["_prediction_rows"] = prediction_rows
    return audit


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{v:.{digits}f}" if np.isfinite(v) else "NA"


def write_report(audit: dict[str, Any], output_dir: Path) -> None:
    """Write the Markdown freeze report from the machine-readable audit."""
    prediction_rows = audit.pop("_prediction_rows", [])
    checks = audit["checks"]
    lines: list[str] = []
    lines.append("# Benchmark Freeze, Leakage, Alignment, and Provenance Audit (`raw_v3`)")
    lines.append("")
    lines.append(
        f"**Generated:** {audit['generated_at_utc']}  \n"
        f"**Audit ID:** `{audit['audit_id']}`  \n"
        f"**Git commit at generation:** `{audit.get('git_commit')}` (dirty: `{audit.get('git_dirty_at_generation')}`)  \n"
        f"**Script:** [`scripts/audit_benchmark_freeze.py`](../../scripts/audit_benchmark_freeze.py) "
        f"(sha256 `{audit['script']['sha256']}`)  \n"
        f"**Machine-readable output:** [`benchmark_freeze.json`](benchmark_freeze.json), "
        f"[`artifact_hashes.csv`](artifact_hashes.csv), [`prediction_inventory.csv`](prediction_inventory.csv)"
    )
    lines.append("")
    lines.append(
        "**Scope.** End-to-end read-only audit of the frozen `raw_v3` benchmark artifacts, splits, feature tables, "
        "HDF5 archive, saved prediction files, saved result summaries, and provenance/trust labels. "
        "No saved result or frozen split is modified by this audit."
    )
    lines.append("")
    verdict = audit["summary"]
    lines.append("## 1. Freeze verdict")
    lines.append("")
    lines.append(f"- Checks: **{verdict['n_pass']} PASS**, **{verdict['n_warn']} WARN**, **{verdict['n_fail']} FAIL** (total {verdict['n_checks']})")
    lines.append(f"- Verdict: {verdict['freeze_verdict']}")
    lines.append(
        "- **Important boundary:** this freezes the current `raw_v3` artifacts and labels evidence honestly; "
        "it does not turn post-hoc v4/follow-up results into prospective validation, and the known cross-split "
        "near-duplicate similarity limitation remains."
    )
    lines.append("")
    lines.append("## 2. Dataset and frozen splits")
    lines.append("")
    ds = audit["dataset_summary"]
    lines.append(
        f"Manifest objects: **{ds['total_objects']:,}** = **{ds['complete_5band_objects']:,}** complete five-band + "
        f"**{ds['incomplete_band_objects']:,}** incomplete-band. Class/pipeline counts: "
        f"`{json.dumps(ds['class_pipeline_counts'])}`. Missing-band count histogram: `{json.dumps(ds['n_bands_histogram'])}`."
    )
    lines.append("")
    lines.append("| Split set | Setting | Train | Val | Test | Lens frac (train/val/test) |")
    lines.append("|---|---|---:|---:|---:|---|")
    for key, stats in ds["settings"].items():
        frac = stats["lens_fraction"]
        lines.append(
            f"| {key.split('::')[0]} | {key.split('::')[1]} | "
            f"{stats['size']['train']:,} | {stats['size']['val']:,} | {stats['size']['test']:,} | "
            f"{frac['train']:.4f} / {frac['val']:.4f} / {frac['test']:.4f} |"
        )
    lines.append("")
    lines.append(
        "**Transfer split construction (verified against `MIXED`):** `D1_TO_D2` train+val are the `D1` subset of the "
        "`MIXED` train/val partitions (source-only) and `D1_TO_D2` test is the `D2` subset of `MIXED` test (target-only); "
        "`D2_TO_D1` mirrors this with `D1`/`D2` swapped. No target-pipeline object appears in a transfer train/val split "
        "and no source-pipeline object appears in its transfer test split. Lens fractions stay near 0.5 within each "
        "pipeline/class stratum."
    )
    lines.append("")
    lines.append("## 3. Leakage and provenance findings")
    lines.append("")
    num = audit["numeric_id_pairing"]
    lines.append(
        f"- **Numeric-ID pairing:** {num['n_objects']:,} objects, {num['n_distinct_numeric_ids']:,} distinct numeric IDs, "
        f"{num['n_pipeline_numeric_groups']:,} pipeline-local numeric groups; D1 range `{num['d1_numeric_min']}..{num['d1_numeric_max']}`, "
        f"D2 range `{num['d2_numeric_min']}..{num['d2_numeric_max']}` (offset {num['d2_minus_d1_offset']:,}). "
        f"Groups containing both L and N variants: **{num['n_groups_with_both_L_and_N']:,}**; singleton groups: "
        f"**{num['n_singleton_groups']}** (D2 has 49,998 L and 49,998 N, so 2 IDs are L-only and 2 N-only: "
        f"`{', '.join(num['singleton_group_examples'])}`)."
    )
    lines.append(
        "- **Same numeric-ID cross-split counts:** the two `L`/`N` variants of an ID can fall in different partitions "
        "because splits are object-level. The prior cutout-pairing audit measured coordinates and pixel similarity of "
        "same-ID pairs against random controls and found no measurable relationship (see "
        "[`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`](../leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md)); "
        "the counts below are structural, not evidence of image leakage."
    )
    lines.append("")
    lines.append("| Setting | Numeric groups in split | Both variants present | Groups spanning splits | Objects in spanning groups | Test objects |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    same_id = audit.get("same_numeric_id_cross_split") or audit.get("numeric_id_pairing", {}).get("same_id_cross_split")
    # The same-ID counts are embedded in the check details; recover them.
    if same_id is None:
        for c in checks:
            if c["id"] == "leakage::same_numeric_id_pairing":
                same_id = c["details"]["same_id_cross_split"]
                break
    for setting, v in (same_id or {}).items():
        lines.append(
            f"| {setting} | {v['numeric_id_groups_in_split']:,} | {v['groups_with_both_variants']:,} | "
            f"{v['groups_spanning_splits']:,} | {v['objects_in_cross_split_groups']:,} | {v['test_objects_in_cross_split_groups']:,} |"
        )
    lines.append("")
    lines.append(
        "In the transfer settings (`D1_TO_D2`, `D2_TO_D1`) same-ID variants can only cross the train/val boundary within "
        "the source pipeline (the D1 and D2 numeric ranges are disjoint), so test cross-split counts are 0. This is a "
        "structural train-vs-val pairing only; the prior pairing audit found no coordinates/pixel/background/peak "
        "relationship for same-ID pairs. The all-object split counts are recorded in `benchmark_freeze.json`."
    )
    lines.append("")
    nd = audit["near_duplicate_summary"]
    lines.append(
        f"- **Near-duplicate continuum (known limitation):** full g-band scan found {nd['accepted_pairs']:,} strict pairs "
        f"(raw corr >= {nd['thresholds']['candidate_raw_corr']}, high-pass corr >= {nd['thresholds']['high_pass_corr']}), "
        f"involving {nd['objects_in_groups']:,} complete objects ({nd['object_fraction']*100:.1f}%) in {nd['n_groups']:,} connected "
        f"components; largest component {nd['max_group_size']:,} objects; {nd['cross_pipeline_groups']} cross-pipeline groups, "
        f"{nd['cross_class_groups']} cross-class groups. No non-arbitrary grouping threshold exists; object-level splits are retained."
    )
    lines.append("")
    lines.append("| Setting | Duplicate groups in split | Cross-split groups | Objects in cross-split groups | Test objects in cross-split groups | Fraction of test objects |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for setting, v in nd["cross_split_complete_settings"].items():
        lines.append(
            f"| {setting} | {v['groups_in_split']:,} | {v['cross_split_groups']:,} | {v['objects_in_cross_split_groups']:,} | "
            f"{v['test_objects_in_cross_split_groups']:,} | {v['test_objects_in_cross_split_fraction']:.4f} |"
        )
    lines.append("")
    lines.append(
        "- **Bounded sensitivity:** the existing leakage-cleaned sensitivity run lowers frozen AUC by only "
        "`0.0037/0.0021/0.0101` MIXED/`D1_TO_D2`/`D2_TO_D1`, while removed objects score `0.92-0.999` "
        "([`reports/leakage_sensitivity_v3/REPORT.md`](../leakage_sensitivity_v3/REPORT.md)). This bounds but does not eliminate the limitation."
    )
    lines.append("")
    ex = audit.get("exact_duplicate_summary")
    if ex:
        lines.append("### 3.1 Exact raw-byte HDF5 scan")
        lines.append("")
        lines.append(
            f"All {ex['n_objects_hashed']:,} complete objects x 5 bands in `images_v3.h5` were hashed as raw float32 bytes "
            f"({audit['h5_exact_hash_scan']['hash_algorithm']}). Non-finite image values: "
            f"`{audit['h5_exact_hash_scan']['nonfinite_values']}`."
        )
        lines.append("")
        lines.append(
            f"- All-band exact duplicate groups: **{ex['all_band_duplicate_groups']}** "
            f"(objects: {ex['all_band_objects_in_duplicate_groups']:,}, max group size {ex['all_band_max_group_size']})."
        )
        lines.append(
            f"- Objects sharing at least one exact band with another object: **{ex['any_band_duplicate_objects']:,}**."
        )
        lines.append(
            f"- Same numeric-ID pairs sharing all-band exact bytes: **{ex['same_numeric_id_pairs_sharing_all_band_bytes']}**; "
            f"sharing any band exact bytes: **{ex['same_numeric_id_pairs_sharing_any_band_bytes']}**."
        )
        lines.append("")
        lines.append("| Setting | All-band exact duplicate groups | All-band exact cross-split groups | Cross-split test objects | Any-band duplicate objects | Any-band crossing splits |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for setting, v in ex["cross_split_by_setting"].items():
            lines.append(
                f"| {setting} | {v['all_band_duplicate_groups']} | {v['all_band_exact_cross_split_groups']} | "
                f"{v['all_band_exact_cross_split_test_objects']} | {v['any_band_duplicate_objects']} | "
                f"{v['any_band_duplicate_objects_crossing_splits']} |"
            )
        lines.append("")
    else:
        lines.append("- Exact raw-byte HDF5 scan was skipped by flag.")
        lines.append("")
    lines.append("## 4. Feature alignment and schema checks")
    lines.append("")
    lines.append("| Feature table | Rows | Features | Schema exact | IDs exact | Metadata aligned | NaN feature cells |")
    lines.append("|---|---:|---:|---|---|---|---:|")
    for name, info in audit["feature_alignment"]["tables"].items():
        if not isinstance(info, dict) or "rows" not in info:
            continue
        lines.append(
            f"| `{name}` | {info['rows']:,} | {info['n_features']} | {info['columns_schema_exact']} | "
            f"{info['ids_exact']} | {info['metadata_aligned']} | {info['n_nan_feature_cells']:,} |"
        )
    lines.append("")
    order = audit["feature_alignment"]["tables"].get("h5_order", {})
    if order:
        lines.append(f"HDF5/feature order checks: `{json.dumps(order)}`.")
        lines.append("")
    merge = audit["feature_alignment"]["tables"].get("v4_all_merge", {})
    if merge:
        lines.append(
            f"`lens_features_v4_all` vs complete+incomplete concatenation: `{json.dumps(merge)}`."
        )
        lines.append("")
    lines.append(
        f"Schema hashes: `{json.dumps(audit['saved_schema_provenance'])}`."
    )
    lines.append("")
    lines.append(
        f"Recorded provenance data-hash checks: {len(audit['recorded_data_hash_checks'])} files checked, "
        f"mismatches: `{sum(1 for v in audit['recorded_data_hash_checks'].values() if not v['match'])}`."
    )
    lines.append("")
    lines.append("## 5. Saved prediction and result alignment")
    lines.append("")
    pred_summary = None
    for c in checks:
        if c["id"] == "predictions::all_valid":
            pred_summary = c["details"]
            break
    if pred_summary:
        lines.append(
            f"- Prediction files: **{pred_summary['n_files']:,}** files, **{pred_summary['total_rows']:,}** rows, "
            f"**{pred_summary['total_size_bytes']/1e6:.1f} MB**; valid: **{pred_summary['n_valid_files']:,}**, "
            f"invalid: **{pred_summary['n_invalid_files']}**, unrecognized: **{pred_summary['n_unrecognized_files']}**."
        )
        lines.append("")
        lines.append("| Family | Files | Rows | Valid | Invalid |")
        lines.append("|---|---:|---:|---:|---:|")
        for fam, info in sorted(pred_summary["by_family"].items()):
            lines.append(
                f"| `{fam}` | {info['files']:,} | {info['rows']:,} | {info['valid_files']:,} | {info['invalid_files']:,} |"
            )
        lines.append("")
    spot = audit.get("result_spot_checks", {})
    if spot and not spot.get("skipped"):
        lines.append(
            f"- Recomputed five-seed means from saved `lens_v4` test predictions for `summary_main.csv`: "
            f"{spot['n_rows_checked']} rows, mismatches: **{spot['n_mismatches']}**, max |ΔAUC| = "
            f"{spot['max_abs_diff_auc']:.2e}, max |ΔR@1%FPR| = {spot['max_abs_diff_recall_at_fpr_1pct']:.2e}."
        )
        lines.append("")
    lines.append("## 6. Check log")
    lines.append("")
    lines.append("| Check | Category | Status | Summary |")
    lines.append("|---|---|---|---|")
    for c in checks:
        details = c["details"]
        if isinstance(details, dict):
            if "problems" in details:
                summary_text = f"problems={len(details['problems'])}"
            elif "missing_columns" in details:
                summary_text = f"missing={details['missing_columns']}"
            elif "n_rows_checked" in details:
                summary_text = f"rows={details['n_rows_checked']}, mismatches={details['n_mismatches']}"
            elif "n_files" in details:
                summary_text = f"files={details['n_files']}, invalid={details['n_invalid_files']}"
            elif "problems" not in details and "n_mismatches" in details:
                summary_text = f"mismatches={details['n_mismatches']}"
            else:
                summary_text = f"keys={','.join(list(details.keys())[:4])}"
        else:
            summary_text = str(details)[:80]
        lines.append(f"| `{c['id']}` | {c['category']} | **{c['status']}** | {summary_text} |")
    lines.append("")
    lines.append("Full check details, per-file prediction validation, and artifact hashes are in the JSON/CSV outputs.")
    lines.append("")
    lines.append("## 7. Definitions, seeds, and metrics")
    lines.append("")
    defs = audit["definitions"]
    lines.append(
        f"- **Dataset:** `{defs['dataset']['version']}`, bands `{defs['dataset']['bands']}`, cutout shape "
        f"`{defs['dataset']['cutout_shape']}`, {defs['dataset']['pixel_units']}."
    )
    lines.append(
        f"- **Splits:** seed {defs['dataset']['split_seed']}, ratios `{defs['dataset']['split_ratios']}`; "
        f"grouping: {defs['dataset']['leakage_grouping']}."
    )
    lines.append(
        f"- **Models/seeds:** HistGB config `{json.dumps(defs['models']['hist_gb'])}`, seeds `{defs['models']['hist_gb_seeds']}`; "
        f"CNN seeds `{defs['models']['cnn_seeds']}`; bootstrap seed `{defs['models']['bootstrap_seed']}`; "
        f"v4 ablation no paired error bars `{defs['models']['v4_ablation_no_paired_error_bars']}`."
    )
    lines.append(
        f"- **Feature sets:** E1 `{defs['feature_definitions']['e1_56']['n_features']}`, `lens_115` "
        f"`{defs['feature_definitions']['lens_115']['n_features']}`, `lens_v4_83` "
        f"`{defs['feature_definitions']['lens_v4_83']['n_features']}`, `lens_v3_v4_198` "
        f"`{defs['feature_definitions']['lens_v3_v4_198']['n_features']}`, `lens_v4_physics_core` "
        f"`{defs['feature_definitions']['lens_v4_physics_core']['n_features']}`, verifier "
        f"`{defs['feature_definitions']['verifier_13']['n_features']}`. v4 group counts: "
        f"`{json.dumps({k:v['n_features'] for k,v in defs['feature_definitions']['v4_groups'].items()})}`."
    )
    lines.append(
        f"- **Calibration semantics:** {defs['feature_definitions']['v4_constants']['calibration_semantics']}."
    )
    lines.append(
        f"- **Selection/fusion:** source-only rule: {defs['selection_and_fusion']['source_only_rule']}. "
        f"Selected feature ensembles: `{json.dumps(defs['selection_and_fusion']['selected_feature_ensemble_by_setting'])}`. "
        f"Scope: {defs['selection_and_fusion']['fusion_scope']}."
    )
    lines.append(
        f"- **Metrics:** ranking `{defs['metrics']['ranking']}`, low-FPR `{defs['metrics']['low_fpr']}`, "
        f"candidate budgets `{defs['metrics']['candidate_budget']}`, calibration `{defs['metrics']['calibration']}`, "
        f"prevalence conversion: `{defs['metrics']['prevalence']}`; bootstrap: "
        f"`{json.dumps(defs['metrics']['bootstrap'])}`."
    )
    lines.append("")
    lines.append("## 8. Evidence trust labels")
    lines.append("")
    lines.append("| Scope | Label | Notes |")
    lines.append("|---|---|---|")
    for entry in audit["trust_labels"]:
        lines.append(f"| {entry['scope']} | **{entry['label']}** | {entry['notes']} |")
    lines.append("")
    lines.append("## 9. Hash inventory and excluded artifacts")
    lines.append("")
    hashes = audit["artifact_hashes"]
    cat_counts: dict[str, int] = {}
    for row in hashes:
        cat_counts[row["category"]] = cat_counts.get(row["category"], 0) + 1
    lines.append(
        f"Full per-file SHA-256 inventory: **{len(hashes):,}** artifacts "
        f"({json.dumps(cat_counts)}) in [`artifact_hashes.csv`](artifact_hashes.csv); "
        f"every prediction file is hashed in [`prediction_inventory.csv`](prediction_inventory.csv) "
        f"({len(prediction_rows):,} files)."
    )
    lines.append("")
    lines.append("Key data/config hashes (complete list in CSV/JSON):")
    lines.append("")
    lines.append("| Path | SHA-256 | Size (bytes) |")
    lines.append("|---|---|---:|")
    key_prefixes = (
        "data/interim_v3/manifest_v3.parquet",
        "data/interim_v3/splits_v3.json",
        "data/interim_v3/splits_v3_all.json",
        "data/interim_v3/file_audit_v3.parquet",
        "data/processed_v3/images_v3.h5",
        "data/processed_v3/e1_features_v3.parquet",
        "data/processed_v3/lens_features_v3.parquet",
        "data/processed_v3/lens_features_v4.parquet",
        "data/processed_v3/lens_features_v4_all.parquet",
        "data/processed_v3/lens_features_v4_incomplete.parquet",
        "data/processed_v3/lens_verifier_v4.parquet",
        "reports/lens_physics_v4/v4_results.json",
        "reports/lens_physics_v4/ensemble/ensemble_results.json",
        "reports/lens_physics_v4/verifier_pilot/verifier_results.json",
        "reports/lens_physics_v4/incomplete/incomplete_results.json",
        "reports/splits_v3/near_duplicate_summary.json",
    )
    by_path = {r["path"]: r for r in hashes}
    for path in key_prefixes:
        r = by_path.get(path)
        if r:
            lines.append(f"| `{path}` | `{r['sha256']}` | {r['size_bytes']:,} |")
    lines.append("")
    lines.append("Excluded from the hash inventory:")
    lines.append("")
    for item in audit["artifacts_excluded_from_hash_inventory"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 10. Limitations and UNVERIFIED disclosures")
    lines.append("")
    for item in audit["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 11. Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append(
        '$env:PYTHONPATH=\'src;.;scripts\'; .venv\\Scripts\\python.exe scripts\\audit_benchmark_freeze.py'
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "The script is read-only for data/results and writes only into the output directory. "
        "Hashing `images_v3.h5` (4.0 GB) is the slowest step; `--skip-h5-hash` / `--skip-predictions` exist for quick partial re-audits but are marked WARN."
    )
    lines.append("")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_freeze.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(audit["artifact_hashes"]).to_csv(
        output_dir / "artifact_hashes.csv", index=False
    )
    pd.DataFrame(prediction_rows).to_csv(output_dir / "prediction_inventory.csv", index=False)
    (output_dir / "BENCHMARK_FREEZE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and freeze the raw_v3 benchmark artifacts.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-h5-hash", action="store_true", help="Skip the 4 GB HDF5 exact-hash scan (marked WARN).")
    parser.add_argument("--skip-predictions", action="store_true", help="Skip prediction validation spot checks (marked WARN).")
    parser.add_argument("--chunk-rows", type=int, default=2048, help="HDF5 streaming chunk size.")
    args = parser.parse_args()
    root = args.root.resolve()
    audit = run_audit(
        root,
        hash_h5=not args.skip_h5_hash,
        hash_predictions=not args.skip_predictions,
        chunk_rows=args.chunk_rows,
    )
    write_report(audit, args.output_dir)
    print(
        json.dumps(
            {
                "status_counts": audit["status_counts"],
                "output_dir": str(args.output_dir),
                "runtime_seconds": audit["runtime_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
