"""Stage A: Extract the frozen 56 E1 features for the revised v2 dataset.

This script reads data/interim_v2/manifest_v2.parquet (4,000 objects), loads
each object's five FITS cutouts (g, r, i, z, y) using lensed_agn.fits_io,
computes the 56 pixel-only features via lensed_agn.features.extract_features,
validates schema/finiteness/determinism, and writes:
  - data/processed_v2/e1_features_v2.parquet
  - data/processed_v2/e1_features_v2.csv
  - reports/baseline_v2/e1_features_v2_provenance.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.features import extract_features  # noqa: E402
from lensed_agn.fits_io import BANDS, read_image  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash  # noqa: E402


METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "pipeline_name",
    "class_code",
    "label",
)


def extract_v2_feature_table(
    manifest_df: pd.DataFrame,
    project_root: Path,
) -> pd.DataFrame:
    """Extract the 56 E1 features for every object in manifest_v2.

    Args:
        manifest_df: Validated one-row-per-object manifest DataFrame.
        project_root: Repository root for resolving relative FITS paths.

    Returns:
        DataFrame with 56 E1 feature columns followed by metadata columns,
        sorted by object_id.
    """
    ordered = manifest_df.sort_values("object_id", kind="mergesort").reset_index(drop=True)
    records: list[dict[str, Any]] = []

    for row in ordered.itertuples(index=False):
        images = {
            band: read_image(project_root / getattr(row, f"path_{band}"))
            for band in BANDS
        }
        feats = extract_features(images)
        feats.update(
            {
                "object_id": row.object_id,
                "pipeline_code": row.pipeline_code,
                "pipeline_name": row.pipeline_name,
                "class_code": row.class_code,
                "label": int(row.label),
            }
        )
        records.append(feats)

    df = pd.DataFrame(records)
    df = df.loc[:, [*E1_FEATURE_NAMES, *METADATA_COLUMNS]]
    validate_v2_feature_table(df, expected_rows=len(ordered))
    return df


def validate_v2_feature_table(df: pd.DataFrame, expected_rows: int = 4000) -> None:
    """Validate row count, exact 56-feature allow-list, uniqueness, and finiteness.

    Args:
        df: Extracted feature DataFrame.
        expected_rows: Expected number of object rows.

    Raises:
        ValueError: If any schema, uniqueness, label, or finiteness check fails.
    """
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df["object_id"].isna().any() or df["object_id"].duplicated().any():
        raise ValueError("object_id must be non-null and unique")

    expected_cols = [*E1_FEATURE_NAMES, *METADATA_COLUMNS]
    if list(df.columns) != expected_cols:
        raise ValueError("Feature table columns do not match expected 56 features + metadata")
    if len(E1_FEATURE_NAMES) != 56:
        raise ValueError(f"Expected 56 features, got {len(E1_FEATURE_NAMES)}")
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels: {sorted(df['label'].unique())}")

    matrix = df.loc[:, list(E1_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Extracted feature matrix contains NaN or infinite values")


def check_determinism(manifest_df: pd.DataFrame, project_root: Path, n_check: int = 20) -> bool:
    """Re-extract a subset of objects and verify bitwise-identical feature values.

    Args:
        manifest_df: Full manifest DataFrame.
        project_root: Repository root.
        n_check: Number of objects to re-extract.

    Returns:
        True if re-extraction is bitwise identical.
    """
    sub = manifest_df.sort_values("object_id").head(n_check)
    a = extract_v2_feature_table(sub, project_root=project_root)
    b = extract_v2_feature_table(sub, project_root=project_root)
    return bool(
        np.array_equal(
            a.loc[:, list(E1_FEATURE_NAMES)].to_numpy(),
            b.loc[:, list(E1_FEATURE_NAMES)].to_numpy(),
        )
    )


def main() -> None:
    """CLI entry point for Stage A E1 feature extraction on raw_v2."""
    parser = argparse.ArgumentParser(description="Extract 56 E1 features for raw_v2.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/interim_v2/manifest_v2.parquet",
        help="Path to manifest_v2.parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed_v2/e1_features_v2.parquet",
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--provenance-output",
        type=Path,
        default=ROOT / "reports/baseline_v2/e1_features_v2_provenance.json",
        help="Output provenance JSON path.",
    )
    args = parser.parse_args()

    manifest_df = pd.read_parquet(args.manifest)
    feature_df = extract_v2_feature_table(manifest_df, project_root=ROOT)
    is_deterministic = check_determinism(manifest_df, project_root=ROOT, n_check=20)
    if not is_deterministic:
        raise RuntimeError("Determinism check failed on 20-object re-extraction")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_output = args.output.with_suffix(".csv")
    feature_df.to_parquet(args.output, index=False)
    feature_df.to_csv(csv_output, index=False)

    args.provenance_output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "stage": "STAGE_A_E1_V2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "manifest_path": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "output_parquet": str(args.output),
        "output_parquet_sha256": sha256_file(args.output),
        "output_csv": str(csv_output),
        "feature_count": len(E1_FEATURE_NAMES),
        "feature_names": list(E1_FEATURE_NAMES),
        "feature_schema_sha256": feature_schema_hash(E1_FEATURE_NAMES),
        "metadata_columns": list(METADATA_COLUMNS),
        "n_objects": len(feature_df),
        "deterministic_recheck_20_objects": is_deterministic,
    }
    args.provenance_output.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Extracted {len(feature_df)} rows x {len(E1_FEATURE_NAMES)} features -> {args.output}")
    print(f"Determinism check (20 objects): {is_deterministic}")


if __name__ == "__main__":
    main()
