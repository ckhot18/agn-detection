"""Extract the 115 physics-informed multi-band features for raw_v3.

Streams complete five-band objects from ``data/processed_v3/images_v3.h5`` in
batches, applies :func:`lensed_agn.lens_features.extract_batch_features`, and
validates schema, finiteness, row alignment, and determinism.

Outputs:
  - data/processed_v3/lens_features_v3.parquet
  - reports/phase12_physics_features/feature_provenance.json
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
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_features import (  # noqa: E402
    LENS_FEATURE_NAMES,
    extract_batch_features,
    feature_schema_hash,
)
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402


METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
)


def extract_lens_feature_table(
    manifest_path: Path,
    h5_path: Path,
    batch_size: int = 256,
    max_objects: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract all lens features for complete five-band objects in ``h5_path``.

    Args:
        manifest_path: Path to ``manifest_v3.parquet`` (row keyed by object_id).
        h5_path: Path to ``images_v3.h5`` with datasets ``images`` and ``object_id``.
        batch_size: Number of objects read from HDF5 per batch.
        max_objects: Optional cap used for quick tests.

    Returns:
        Tuple ``(feature_table, metadata)`` where the table has metadata columns
        followed by the 115 feature columns, and metadata records runtime and
        alignment counts.
    """
    t0 = time.perf_counter()
    manifest_df = pd.read_parquet(manifest_path)
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    meta_lookup = complete_df.set_index("object_id")

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in LENS_FEATURE_NAMES}
    meta_rows: list[dict[str, Any]] = []
    with h5py.File(h5_path, "r") as hf:
        image_ds = hf["images"]
        raw_ids = hf["object_id"][:]
        object_ids = [
            x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
            for x in raw_ids
        ]
        n_total = len(object_ids)
        n_objects = n_total if max_objects is None else min(n_total, max_objects)
        if n_objects <= 0:
            raise ValueError(f"No objects found in {h5_path}")

        for start in range(0, n_objects, batch_size):
            end = min(start + batch_size, n_objects)
            batch_ids = object_ids[start:end]
            images = image_ds[start:end]
            feats = extract_batch_features(images)
            for name in LENS_FEATURE_NAMES:
                chunks[name].append(feats[name].astype(np.float32))
            for oid in batch_ids:
                if oid not in meta_lookup.index:
                    raise ValueError(f"HDF5 object_id {oid!r} missing from complete manifest")
                row = meta_lookup.loc[oid]
                meta_rows.append(
                    {
                        "object_id": oid,
                        "pipeline_code": str(row["pipeline_code"]),
                        "class_code": str(row["class_code"]),
                        "label": int(row["target"]),
                    }
                )
            if end % 20480 == 0 or end == n_objects:
                elapsed = time.perf_counter() - t0
                print(f"[lens_features_v3] {end:,}/{n_objects:,} objects ({elapsed:.1f}s)")

    meta_df = pd.DataFrame(meta_rows, columns=list(METADATA_COLUMNS))
    feature_data = {name: np.concatenate(chunks[name]) for name in LENS_FEATURE_NAMES}
    feature_df = pd.DataFrame(feature_data, columns=list(LENS_FEATURE_NAMES))
    # Put metadata first for readable parquet inspection; schema checks use names.
    df = pd.concat([meta_df, feature_df], axis=1)
    validate_lens_feature_table(df, expected_rows=n_objects)

    # Determinism check: re-extract the first 8 objects and compare to float32 output.
    n_check = min(8, n_objects)
    with h5py.File(h5_path, "r") as hf:
        first = hf["images"][:n_check]
    re_feats = extract_batch_features(first)
    reference = df.iloc[:n_check]
    max_diff = 0.0
    for name in LENS_FEATURE_NAMES:
        diff = float(np.max(np.abs(re_feats[name] - reference[name].to_numpy(dtype=np.float64))))
        max_diff = max(max_diff, diff)
    if max_diff > 1e-4:
        raise RuntimeError(f"Determinism check failed: max feature difference {max_diff}")

    group_counts = meta_df.groupby(["pipeline_code", "class_code"]).size()
    metadata_counts = {f"{pipeline}_{cls}": int(count) for (pipeline, cls), count in group_counts.items()}
    info = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(n_objects),
        "h5_total_objects": int(n_total),
        "n_features": len(LENS_FEATURE_NAMES),
        "feature_schema_hash": feature_schema_hash(),
        "determinism_max_abs_diff": max_diff,
        "manifest_sha256": sha256_file(manifest_path),
        "h5_path": str(h5_path),
        "h5_size_bytes": int(h5_path.stat().st_size),
        "metadata_counts": metadata_counts,
    }
    return df, info


def validate_lens_feature_table(df: pd.DataFrame, expected_rows: int) -> None:
    """Validate row count, metadata alignment, exact feature schema, and finiteness."""
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df["object_id"].isna().any() or df["object_id"].duplicated().any():
        raise ValueError("object_id must be non-null and unique")
    missing_cols = [c for c in (*METADATA_COLUMNS, *LENS_FEATURE_NAMES) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols[:5]}")
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels: {sorted(df['label'].unique())}")
    matrix = df.loc[:, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        bad = [
            LENS_FEATURE_NAMES[i]
            for i in np.where(~np.isfinite(matrix).all(axis=0))[0]
        ]
        raise ValueError(f"Non-finite feature columns: {bad}")


def main() -> None:
    """CLI entry point for raw_v3 physics-informed feature extraction."""
    parser = argparse.ArgumentParser(description="Extract 115 lens features for raw_v3.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet")
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("reports/phase12_physics_features/feature_provenance.json"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-objects", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df, info = extract_lens_feature_table(
        args.manifest, args.h5, batch_size=args.batch_size, max_objects=args.max_objects
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)

    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "output_parquet": str(args.output),
        "output_size_bytes": int(args.output.stat().st_size),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        **info,
    }
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} rows x {len(LENS_FEATURE_NAMES)} features to {args.output}")


if __name__ == "__main__":
    main()
