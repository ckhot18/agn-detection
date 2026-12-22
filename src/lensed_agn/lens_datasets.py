"""Feature-set definitions and aligned data preparation for raw_v3 lens models.

The E1 and physics-informed lens tables share some column names with different
definitions (for example ``g_background`` and ``g_peak_snr``).  Feature sets
are therefore represented as ordered lists of ``(source, column)`` pairs and
materialised explicitly from the correct source matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .lens_features import FEATURE_GROUPS, LENS_FEATURE_NAMES
from .schema import E1_FEATURE_NAMES


def build_feature_set_specs() -> dict[str, list[tuple[str, str]]]:
    """Return ordered ``(source, column)`` lists for every supported feature set.

    Sources are ``"e1"`` (historical 56-feature table) and ``"lens"``
    (physics-informed 115-feature table).  ``lens_physics_core`` contains only
    shape/morphology, relative multi-band ratios, and multi-peak consistency,
    deliberately excluding absolute background/noise and brightness summaries.
    """
    lens_groups = {
        group: [("lens", name) for name in names]
        for group, names in FEATURE_GROUPS.items()
    }
    specs: dict[str, list[tuple[str, str]]] = {
        "e1_56": [("e1", name) for name in E1_FEATURE_NAMES],
        "lens_115": [("lens", name) for name in LENS_FEATURE_NAMES],
        "e1_lens_171": [("e1", name) for name in E1_FEATURE_NAMES]
        + [("lens", name) for name in LENS_FEATURE_NAMES],
    }
    specs.update(lens_groups)
    specs["lens_physics_core"] = (
        lens_groups["shape_morphology"]
        + lens_groups["multi_band_relative"]
        + lens_groups["multi_peak"]
    )
    return specs


def validate_feature_frame(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    label: str,
) -> None:
    """Check unique object IDs, binary labels, and finite feature values.

    Args:
        frame: Candidate feature table containing metadata and feature columns.
        feature_names: Exact ordered feature schema expected in the table.
        label: Human-readable table name used in error messages.

    Raises:
        ValueError: If required columns are missing, IDs are null/duplicated,
            labels are not in {0, 1}, or any feature value is non-finite.
    """
    required = {"object_id", "pipeline_code", "class_code", "label", *feature_names}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} table missing columns: {sorted(missing)[:5]}")
    if frame["object_id"].isna().any() or frame["object_id"].duplicated().any():
        raise ValueError(f"{label} table has null or duplicate object_id values")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{label} table has labels outside {{0, 1}}")
    matrix = frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} feature matrix contains NaN or infinite values")


def prepare_feature_tables(
    e1_path: Path,
    lens_path: Path,
    splits_path: Path,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    dict[str, int],
    dict[str, int],
    dict[str, Any],
]:
    """Load E1 and lens feature tables and align both to the lens-table row order.

    The returned row order is always the lens table order (one row per object).
    E1 rows are reordered to match by ``object_id``, and metadata columns are
    checked for agreement before matrix construction.
    """
    lens_df = pd.read_parquet(lens_path)
    e1_df = pd.read_parquet(e1_path)
    validate_feature_frame(lens_df, LENS_FEATURE_NAMES, "lens")
    validate_feature_frame(e1_df, E1_FEATURE_NAMES, "E1")

    base_ids = lens_df["object_id"].to_numpy()
    e1_by_id = e1_df.set_index("object_id")
    missing_e1 = set(base_ids) - set(e1_by_id.index)
    if missing_e1:
        raise ValueError(f"{len(missing_e1)} lens-table objects missing from E1 table")
    e1_aligned = e1_by_id.loc[base_ids]

    meta_df = lens_df[["object_id", "pipeline_code", "class_code", "label"]].reset_index(drop=True)
    for column in ("pipeline_code", "class_code", "label"):
        if not np.array_equal(meta_df[column].to_numpy(), e1_aligned[column].to_numpy()):
            raise ValueError(f"Metadata column {column!r} disagrees between E1 and lens tables")

    e1_matrix = e1_aligned.loc[:, list(E1_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    lens_matrix = lens_df.loc[:, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    e1_index = {name: i for i, name in enumerate(E1_FEATURE_NAMES)}
    lens_index = {name: i for i, name in enumerate(LENS_FEATURE_NAMES)}
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    return meta_df, e1_matrix, lens_matrix, e1_index, lens_index, splits


def split_row_indices(meta_df: pd.DataFrame, split_ids: list[str]) -> np.ndarray:
    """Map split object_id strings to positional row indices in ``meta_df``."""
    positions = pd.Series(np.arange(len(meta_df), dtype=np.int64), index=meta_df["object_id"])
    missing = set(split_ids) - set(positions.index)
    if missing:
        raise ValueError(f"{len(missing)} split IDs missing from feature table")
    idx = positions.loc[split_ids].to_numpy(dtype=np.int64)
    if len(idx) != len(split_ids):
        raise ValueError("Split IDs produced duplicate row mappings")
    return idx


def materialize_split_matrices(
    spec: list[tuple[str, str]],
    e1_matrix: np.ndarray,
    lens_matrix: np.ndarray,
    e1_index: dict[str, int],
    lens_index: dict[str, int],
    row_indices: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Build train/val/test matrices for one feature specification.

    Only requested rows are copied.  Column order follows ``spec`` exactly.
    Display names are source-qualified only when a specification mixes E1 and
    lens features, so single-source feature sets keep their plain schema names.
    """
    parts: dict[str, list[np.ndarray]] = {name: [] for name in row_indices}
    sources_used = {source for source, _ in spec}
    mixed_sources = len(sources_used) > 1
    display_names: list[str] = []
    for source, name in spec:
        if source == "e1":
            column_data = e1_matrix[:, e1_index[name]]
        elif source == "lens":
            column_data = lens_matrix[:, lens_index[name]]
        else:
            raise ValueError(f"Unknown feature source: {source!r}")
        display_names.append(f"{source}::{name}" if mixed_sources else name)
        for split_name, rows in row_indices.items():
            parts[split_name].append(column_data[rows, None])
    matrices = {split_name: np.hstack(cols) for split_name, cols in parts.items()}
    return matrices, display_names
