"""PART A: Extract the frozen 56 E1 features from data/processed_v3/images_v3.h5.

Streams complete 5-band objects in batches from HDF5, computes the exact 56
pixel-only E1 features via lensed_agn.features.extract_features, validates
schema/finiteness/determinism, and writes:
  - data/processed_v3/e1_features_v3.parquet
  - data/processed_v3/e1_features_v3.csv
  - reports/baseline_v3/feature_provenance.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.features import extract_features  # noqa: E402
from lensed_agn.fits_io import BANDS  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash  # noqa: E402


METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
)


def extract_v3_feature_table(
    manifest_path: Path,
    h5_path: Path,
    batch_size: int = 1024,
    max_objects: int | None = None,
) -> pd.DataFrame:
    """Extract the 56 E1 features for complete 5-band objects in images_v3.h5.

    Args:
        manifest_path: Path to manifest_v3.parquet.
        h5_path: Path to images_v3.h5.
        batch_size: Number of objects to read per HDF5 batch.
        max_objects: Optional cap for testing.

    Returns:
        DataFrame with 56 E1 feature columns followed by METADATA_COLUMNS.
    """
    t0 = time.perf_counter()
    manifest_df = pd.read_parquet(manifest_path)
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    meta_lookup = complete_df.set_index("object_id")

    records: list[dict[str, Any]] = []
    with h5py.File(h5_path, "r") as hf:
        img_ds = hf["images"]
        raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
        n_obj = len(h5_ids) if max_objects is None else min(len(h5_ids), max_objects)

        for start in range(0, n_obj, batch_size):
            end = min(start + batch_size, n_obj)
            batch_imgs = img_ds[start:end]
            for local_idx in range(end - start):
                oid = h5_ids[start + local_idx]
                row_meta = meta_lookup.loc[oid]
                cube = batch_imgs[local_idx]
                images = {band: cube[b_idx].astype(np.float64) for b_idx, band in enumerate(BANDS)}
                feats = extract_features(images)
                feats.update(
                    {
                        "object_id": oid,
                        "pipeline_code": str(row_meta["pipeline_code"]),
                        "class_code": str(row_meta["class_code"]),
                        "label": int(row_meta["target"]),
                    }
                )
                records.append(feats)

            if end % 20000 == 0 or end == n_obj:
                elapsed = time.perf_counter() - t0
                print(f"[e1_v3] Extracted {end:,} / {n_obj:,} objects ({elapsed:.1f}s)...")

    df = pd.DataFrame(records)
    df = df.loc[:, [*E1_FEATURE_NAMES, *METADATA_COLUMNS]]
    validate_v3_feature_table(df, expected_rows=n_obj)
    return df


def validate_v3_feature_table(df: pd.DataFrame, expected_rows: int) -> None:
    """Validate row count, exact 56-feature allow-list, uniqueness, and finiteness."""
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


def check_determinism(h5_path: Path, df: pd.DataFrame, n_check: int = 20) -> bool:
    """Re-extract the first n_check objects from HDF5 and verify bitwise equality."""
    k = min(n_check, len(df))
    with h5py.File(h5_path, "r") as hf:
        img_ds = hf["images"]
        for idx in range(k):
            cube = img_ds[idx]
            images = {band: cube[b_idx].astype(np.float64) for b_idx, band in enumerate(BANDS)}
            feats = extract_features(images)
            for col in E1_FEATURE_NAMES:
                if float(feats[col]) != float(df.iloc[idx][col]):
                    return False
    return True


def main() -> None:
    """CLI entry point for raw_v3 E1 feature extraction."""
    parser = argparse.ArgumentParser(description="Extract 56 E1 features from images_v3.h5.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument(
        "--output-parquet", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet")
    )
    parser.add_argument(
        "--output-csv", type=Path, default=Path("data/processed_v3/e1_features_v3.csv")
    )
    parser.add_argument(
        "--provenance-path",
        type=Path,
        default=Path("reports/baseline_v3/feature_provenance.json"),
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = extract_v3_feature_table(args.manifest, args.h5, batch_size=args.batch_size)
    is_det = check_determinism(args.h5, df, n_check=20)
    if not is_det:
        raise RuntimeError("Determinism check failed on re-extracted objects")

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output_parquet, index=False)
    df.to_csv(args.output_csv, index=False)

    prov = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(len(df)),
        "n_features": len(E1_FEATURE_NAMES),
        "feature_schema_hash": feature_schema_hash(),
        "determinism_check_passed": is_det,
        "manifest_path": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "h5_path": str(args.h5),
        "output_parquet": str(args.output_parquet),
        "output_csv": str(args.output_csv),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
    }
    args.provenance_path.parent.mkdir(parents=True, exist_ok=True)
    args.provenance_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} rows to {args.output_parquet} in {prov['runtime_seconds']}s")


if __name__ == "__main__":
    main()
