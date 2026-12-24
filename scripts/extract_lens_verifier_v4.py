"""Extract calibration-free physical lens-model verifier features (raw_v3).

The 13 verifier features summarise whether complete five-band cutouts are
consistent with a simple physical lens model: SIS lens-equation consistency of
the strongest multi-band peaks, pair opposition / ring-radius geometry, and
elliptical lens-galaxy light-model subtraction + arc/ring residuals.

Outputs:
  - ``data/processed_v3/lens_verifier_v4.parquet``
  - ``reports/lens_physics_v4/verifier_feature_provenance.json``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from lensed_agn.lens_model_verifier import (  # noqa: E402
    VERIFIER_FEATURE_NAMES,
    VERIFIER_NAN_FEATURES,
    extract_batch_verifier_features,
    verifier_schema_hash,
)
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402

METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
)


def _check_verifier_frame(
    df: pd.DataFrame, expected_rows: int
) -> None:
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df["object_id"].isna().any() or df["object_id"].duplicated().any():
        raise ValueError("object_id must be non-null and unique")
    missing = [c for c in VERIFIER_FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing verifier feature columns: {missing[:5]}")
    matrix = df.loc[:, list(VERIFIER_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if np.isinf(matrix).any():
        bad = [
            VERIFIER_FEATURE_NAMES[i]
            for i in np.where(np.isinf(matrix).any(axis=0))[0]
        ]
        raise ValueError(f"Infinite verifier feature columns: {bad}")
    for i, name in enumerate(VERIFIER_FEATURE_NAMES):
        column = matrix[:, i]
        if name in VERIFIER_NAN_FEATURES:
            if not np.isnan(column).any():
                # Informational only: a tiny subset may have no peak-poor objects.
                continue
        elif not np.isfinite(column).all():
            raise ValueError(f"Non-finite values in verifier feature {name}")


def extract_verifier_complete(
    manifest_path: Path,
    h5_path: Path,
    batch_size: int = 256,
    max_objects: int | None = None,
    workers: int = 4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract verifier features for complete five-band objects in HDF5."""
    t0 = time.perf_counter()
    manifest_df = pd.read_parquet(manifest_path)
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    if complete_df["object_id"].astype(str).duplicated().any():
        raise ValueError("Duplicate complete object_id in manifest")
    meta_lookup = complete_df.assign(
        _oid=complete_df["object_id"].astype(str)
    ).set_index("_oid")

    chunks: dict[str, list[np.ndarray]] = {
        name: [] for name in VERIFIER_FEATURE_NAMES
    }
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

        executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            pending: list[Any] = []
            pending_batches: list[tuple[list[str], int]] = []
            for start in range(0, n_objects, batch_size):
                end = min(start + batch_size, n_objects)
                batch_ids = object_ids[start:end]
                images = image_ds[start:end]
                if executor is not None:
                    pending.append(
                        executor.submit(extract_batch_verifier_features, images)
                    )
                    pending_batches.append((batch_ids, end))
                    if len(pending) >= max(workers * 4, 8):
                        fut = pending.pop(0)
                        ids, e = pending_batches.pop(0)
                        _consume_batch(fut.result(), ids, meta_lookup, chunks, meta_rows)
                        if e % 20480 == 0 or e == n_objects:
                            elapsed = time.perf_counter() - t0
                            print(
                                f"[lens_verifier_v4] {e:,}/{n_objects:,} objects "
                                f"({elapsed:.1f}s)",
                                flush=True,
                            )
                else:
                    feats = extract_batch_verifier_features(images)
                    _consume_batch(
                        feats, batch_ids, meta_lookup, chunks, meta_rows
                    )
                    if end % 20480 == 0 or end == n_objects:
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[lens_verifier_v4] {end:,}/{n_objects:,} objects "
                            f"({elapsed:.1f}s)",
                            flush=True,
                        )
            while pending:
                fut = pending.pop(0)
                ids, e = pending_batches.pop(0)
                _consume_batch(fut.result(), ids, meta_lookup, chunks, meta_rows)
                if e % 20480 == 0 or e == n_objects:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[lens_verifier_v4] {e:,}/{n_objects:,} objects "
                        f"({elapsed:.1f}s)",
                        flush=True,
                    )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    meta_df = pd.DataFrame(meta_rows, columns=list(METADATA_COLUMNS))
    feature_df = pd.DataFrame(
        {name: np.concatenate(chunks[name]) for name in VERIFIER_FEATURE_NAMES}
    )
    df = pd.concat([meta_df, feature_df], axis=1)
    _check_verifier_frame(df, expected_rows=n_objects)

    # Determinism and dtype check on the first 8 objects.
    n_check = min(8, n_objects)
    with h5py.File(h5_path, "r") as hf:
        first = hf["images"][:n_check]
    re_feats = extract_batch_verifier_features(first)
    max_diff = 0.0
    for name in VERIFIER_FEATURE_NAMES:
        original = df[name].iloc[:n_check].to_numpy(dtype=np.float64)
        repeated = re_feats[name]
        if not np.array_equal(np.isnan(original), np.isnan(repeated)):
            raise RuntimeError(f"NaN pattern changed between runs for {name}")
        both = ~np.isnan(original)
        if both.any():
            max_diff = max(
                max_diff, float(np.max(np.abs(original[both] - repeated[both])))
            )
    if max_diff > 1e-4:
        raise RuntimeError(f"Determinism check failed: max diff {max_diff}")

    group_counts = meta_df.groupby(["pipeline_code", "class_code"]).size()
    matrix = df.loc[:, list(VERIFIER_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    nan_counts = {
        name: int(np.isnan(matrix[:, i]).sum())
        for i, name in enumerate(VERIFIER_FEATURE_NAMES)
        if name in VERIFIER_NAN_FEATURES
    }
    info: dict[str, Any] = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(n_objects),
        "h5_total_objects": int(n_total),
        "n_features": len(VERIFIER_FEATURE_NAMES),
        "feature_names": list(VERIFIER_FEATURE_NAMES),
        "nan_features": sorted(VERIFIER_NAN_FEATURES),
        "nan_counts": nan_counts,
        "verifier_schema_hash": verifier_schema_hash(),
        "determinism_max_abs_diff": max_diff,
        "manifest_sha256": sha256_file(manifest_path),
        "h5_path": str(h5_path),
        "h5_size_bytes": int(h5_path.stat().st_size),
        "workers": int(workers),
        "metadata_counts": {
            f"{pipeline}_{cls}": int(count)
            for (pipeline, cls), count in group_counts.items()
        },
    }
    return df, info


def _consume_batch(
    feats: dict[str, np.ndarray],
    batch_ids: list[str],
    meta_lookup: pd.DataFrame,
    chunks: dict[str, list[np.ndarray]],
    meta_rows: list[dict[str, Any]],
) -> None:
    for name in VERIFIER_FEATURE_NAMES:
        chunks[name].append(feats[name].astype(np.float32))
    for oid in batch_ids:
        if oid not in meta_lookup.index:
            raise ValueError(f"HDF5 object_id {oid!r} missing from complete manifest")
        row = meta_lookup.loc[oid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        meta_rows.append(
            {
                "object_id": oid,
                "pipeline_code": str(row["pipeline_code"]),
                "class_code": str(row["class_code"]),
                "label": int(row["target"]),
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract calibration-free lens-model verifier features."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim_v3/manifest_v3.parquet"),
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=Path("data/processed_v3/images_v3.h5"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed_v3/lens_verifier_v4.parquet"),
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("reports/lens_physics_v4/verifier_feature_provenance.json"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df, info = extract_verifier_complete(
        args.manifest,
        args.h5,
        batch_size=args.batch_size,
        max_objects=args.max_objects,
        workers=args.workers,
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
    print(
        f"Saved {len(df):,} rows x {len(VERIFIER_FEATURE_NAMES)} verifier "
        f"features to {args.output} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
