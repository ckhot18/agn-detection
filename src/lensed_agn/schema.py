"""Explicit schema for the fixed E1 feature definition.

This module deliberately freezes the historical E1 column names.  It does not
claim that those names imply calibrated photometry or conventional S/N.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .fits_io import BANDS

FEATURE_SUFFIXES = (
    "background", "noise_mad", "peak_snr", "positive_sum",
    "central_aperture_r2", "central_aperture_r5", "centroid_y_offset",
    "centroid_x_offset", "ellipticity", "radial_rms",
)
STACK_FEATURES = (
    "stack_peak_snr", "detected_peak_count", "brightest_peak_snr",
    "second_peak_snr", "nearest_peak_to_centre_px", "first_peak_pair_distance_px",
)
E1_FEATURE_NAMES = tuple(f"{band}_{suffix}" for band in BANDS for suffix in FEATURE_SUFFIXES) + STACK_FEATURES
REQUIRED_METADATA = ("object_id", "target")
OPTIONAL_METADATA = ("pipeline", "label", "sim_id")


def feature_schema_hash(feature_names: tuple[str, ...] | list[str] = E1_FEATURE_NAMES) -> str:
    """Hash ordered names; changing order is a schema change."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_feature_frame(frame: pd.DataFrame) -> list[str]:
    """Validate exact E1-v1 feature schema and return its ordered allow-list.

    Metadata may be present only under known names.  New numeric columns are
    rejected rather than silently becoming predictive variables.
    """
    missing_metadata = set(REQUIRED_METADATA) - set(frame.columns)
    if missing_metadata:
        raise ValueError(f"Feature table is missing metadata columns: {sorted(missing_metadata)}")
    expected = set(E1_FEATURE_NAMES) | set(REQUIRED_METADATA) | set(OPTIONAL_METADATA)
    unexpected = set(frame.columns) - expected
    missing = set(E1_FEATURE_NAMES) - set(frame.columns)
    if unexpected:
        raise ValueError(f"Feature table has unsupported columns: {sorted(unexpected)}")
    if missing:
        raise ValueError(f"Feature table is missing E1 features: {sorted(missing)}")
    if frame["object_id"].isna().any() or frame["object_id"].duplicated().any():
        raise ValueError("Feature table must contain one non-null row per object_id")
    if not set(frame["target"].unique()).issubset({0, 1}):
        raise ValueError("target must contain only binary values 0 and 1")
    matrix = frame.loc[:, E1_FEATURE_NAMES].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("E1 feature table contains NaN or infinite values")
    return list(E1_FEATURE_NAMES)
