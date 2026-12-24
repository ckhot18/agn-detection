"""Dataset alignment and feature-set specifications for v4 physics features.

The v4 table adds 83 calibration-aware descriptors (multi-band matched
detection, all-pair multiplet geometry, lens-galaxy-subtracted arc/ring
morphology, azimuthal Fourier structure, cross-band coherence, and
scale/texture).  This module keeps the frozen ``raw_v3`` split protocol and
existing E1/``lens_115`` feature definitions intact while adding composite
feature sets and group ablations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .lens_datasets import build_feature_set_specs
from .lens_features import LENS_FEATURE_NAMES
from .lens_features_v4 import (
    V4_FEATURE_GROUPS,
    V4_FEATURE_NAMES,
    feature_schema_hash_v4,
)
from .schema import E1_FEATURE_NAMES

V4_MAIN_FEATURE_SETS: tuple[str, ...] = (
    "lens_115",
    "lens_v4_83",
    "lens_v3_v4_198",
    "lens_v4_physics_core",
)
V4_REFERENCE_FEATURE_SETS: tuple[str, ...] = (
    "e1_56",
    "lens_115",
    "lens_physics_core",
)
V4_GROUP_ONLY_FEATURE_SETS: tuple[str, ...] = tuple(
    f"v4_only_{group}" for group in V4_FEATURE_GROUPS
)
V4_GROUP_LOO_FEATURE_SETS: tuple[str, ...] = tuple(
    f"v4_minus_{group}" for group in V4_FEATURE_GROUPS
)
V4_ABLATION_FEATURE_SETS: tuple[str, ...] = (
    V4_GROUP_ONLY_FEATURE_SETS + V4_GROUP_LOO_FEATURE_SETS
)


def build_v4_feature_specs() -> dict[str, list[tuple[str, str]]]:
    """Return ordered ``(source, column)`` lists for v3 references and v4 sets.

    Sources:
      - ``"e1"``: historical 56-feature table
      - ``"lens"``: v3 115-feature physics table
      - ``"v4"``: 83-feature second-generation physics table
    """
    base_specs = build_feature_set_specs()
    v4_all = [("v4", name) for name in V4_FEATURE_NAMES]
    v3_all = [("lens", name) for name in LENS_FEATURE_NAMES]
    non_detection_groups = [g for g in V4_FEATURE_GROUPS if g != "detection"]
    v4_core = [
        ("v4", name)
        for group in non_detection_groups
        for name in V4_FEATURE_GROUPS[group]
    ]
    specs: dict[str, list[tuple[str, str]]] = {
        "e1_56": base_specs["e1_56"],
        "lens_115": base_specs["lens_115"],
        "lens_physics_core": base_specs["lens_physics_core"],
        "lens_v4_83": v4_all,
        "lens_v3_v4_198": v3_all + v4_all,
        "lens_v4_physics_core": v4_core,
    }
    for group, names in V4_FEATURE_GROUPS.items():
        specs[f"v4_only_{group}"] = [("v4", name) for name in names]
        specs[f"v4_minus_{group}"] = [
            ("v4", name) for name in V4_FEATURE_NAMES if name not in names
        ]
    return specs


def _validate_feature_table(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    label: str,
    allow_nan: bool = False,
) -> None:
    required = {"object_id", "pipeline_code", "class_code", "label", *feature_names}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} table missing columns: {sorted(missing)[:5]}")
    if frame["object_id"].isna().any() or frame["object_id"].duplicated().any():
        raise ValueError(f"{label} table has null or duplicate object_id values")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{label} table has labels outside {{0, 1}}")
    matrix = frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
    if np.isinf(matrix).any():
        raise ValueError(f"{label} feature matrix contains infinite values")
    if not allow_nan and not np.isfinite(matrix).all():
        raise ValueError(f"{label} feature matrix contains NaN or infinite values")


def prepare_v4_feature_tables(
    e1_path: Path,
    v3_path: Path,
    v4_path: Path,
    splits_path: Path,
) -> tuple[
    pd.DataFrame,
    dict[str, np.ndarray],
    dict[str, dict[str, int]],
    dict[str, Any],
]:
    """Load and align E1, v3 (``lens_115``), and v4 feature tables.

    Row order follows the v3 lens table.  Every v4 row must match the v3
    ``object_id`` set and metadata exactly, so feature sets can never silently
    mix mismatched objects.
    """
    v3_df = pd.read_parquet(v3_path)
    e1_df = pd.read_parquet(e1_path)
    v4_df = pd.read_parquet(v4_path)
    _validate_feature_table(v3_df, LENS_FEATURE_NAMES, "v3 lens")
    _validate_feature_table(e1_df, E1_FEATURE_NAMES, "E1")
    _validate_feature_table(v4_df, V4_FEATURE_NAMES, "v4 lens")

    base_ids = v3_df["object_id"].astype(str).to_numpy()
    if set(base_ids) != set(v4_df["object_id"].astype(str)):
        missing = len(set(base_ids) - set(v4_df["object_id"].astype(str)))
        extra = len(set(v4_df["object_id"].astype(str)) - set(base_ids))
        raise ValueError(
            f"v4 table object_ids do not match v3 table (missing={missing}, extra={extra})"
        )
    v4_indexed = v4_df.assign(_oid=v4_df["object_id"].astype(str)).set_index("_oid")
    v4_aligned = v4_indexed.loc[base_ids]
    for column in ("pipeline_code", "class_code", "label"):
        if not np.array_equal(
            v3_df[column].astype(str).to_numpy(),
            v4_aligned[column].astype(str).to_numpy(),
        ):
            raise ValueError(f"Metadata column {column!r} disagrees between v3 and v4 tables")

    e1_indexed = e1_df.assign(_oid=e1_df["object_id"].astype(str)).set_index("_oid")
    missing_e1 = set(base_ids) - set(e1_indexed.index)
    if missing_e1:
        raise ValueError(f"{len(missing_e1)} v3 objects missing from E1 table")
    e1_aligned = e1_indexed.loc[base_ids]
    for column in ("pipeline_code", "class_code", "label"):
        if not np.array_equal(
            v3_df[column].astype(str).to_numpy(),
            e1_aligned[column].astype(str).to_numpy(),
        ):
            raise ValueError(f"Metadata column {column!r} disagrees between E1 and v3 tables")

    meta_df = v3_df[["object_id", "pipeline_code", "class_code", "label"]].reset_index(
        drop=True
    )
    e1_names = E1_FEATURE_NAMES
    matrices = {
        "e1": e1_aligned.loc[:, list(e1_names)].to_numpy(dtype=np.float64),
        "lens": v3_df.loc[:, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64),
        "v4": v4_aligned.loc[:, list(V4_FEATURE_NAMES)].to_numpy(dtype=np.float64),
    }
    indices = {
        "e1": {name: i for i, name in enumerate(e1_names)},
        "lens": {name: i for i, name in enumerate(LENS_FEATURE_NAMES)},
        "v4": {name: i for i, name in enumerate(V4_FEATURE_NAMES)},
    }
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    return meta_df, matrices, indices, splits


def split_row_indices(meta_df: pd.DataFrame, split_ids: list[str]) -> np.ndarray:
    """Map split object_id strings to v3-table row positions."""
    positions = pd.Series(
        np.arange(len(meta_df), dtype=np.int64), index=meta_df["object_id"].astype(str)
    )
    missing = set(split_ids) - set(positions.index)
    if missing:
        raise ValueError(f"{len(missing)} split IDs missing from feature table")
    rows = positions.loc[split_ids].to_numpy(dtype=np.int64)
    if len(rows) != len(split_ids):
        raise ValueError("Split IDs produced duplicate row mappings")
    return rows


def materialize_v4_split_matrices(
    spec: list[tuple[str, str]],
    matrices: dict[str, np.ndarray],
    indices: dict[str, dict[str, int]],
    row_indices: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Build train/val/test matrices for one v3/v4 feature specification."""
    parts: dict[str, list[np.ndarray]] = {name: [] for name in row_indices}
    sources_used = {source for source, _ in spec}
    mixed_sources = len(sources_used) > 1
    display_names: list[str] = []
    for source, name in spec:
        if source not in matrices or source not in indices:
            raise ValueError(f"Unknown feature source: {source!r}")
        column_data = matrices[source][:, indices[source][name]]
        display_names.append(f"{source}::{name}" if mixed_sources else name)
        for split_name, rows in row_indices.items():
            parts[split_name].append(column_data[rows, None])
    out = {split_name: np.hstack(cols) for split_name, cols in parts.items()}
    if len(set(display_names)) != len(display_names):
        raise ValueError("Feature specification produced duplicate display names")
    return out, display_names


def v4_metadata_fingerprints() -> dict[str, str]:
    """Return schema hashes identifying the v4 feature schema."""
    return {
        "v4_feature_schema_hash": feature_schema_hash_v4(),
        "v4_n_features": str(len(V4_FEATURE_NAMES)),
    }
