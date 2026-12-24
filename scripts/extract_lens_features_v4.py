"""Extract second-generation (v4) physics-informed lens features for raw_v3.

The v4 catalogue (83 features) targets the failure modes found by the
retrieval/error audit: multi-band matched detection, all-pair multiplet
geometry and achromatic SED consistency, lens-galaxy-subtracted arc/ring
morphology, PSF/scale robustness, and masked-band support.

Subsets:
  - ``complete``: complete five-band objects from ``data/processed_v3/images_v3.h5``
  - ``incomplete``: incomplete-band objects read from the manifest FITS paths
    with a per-object ``band_mask``
  - ``all``: run both and concatenate into one masked-all table

Outputs:
  - ``data/processed_v3/lens_features_v4.parquet`` (complete)
  - ``data/processed_v3/lens_features_v4_incomplete.parquet`` (incomplete)
  - ``reports/lens_physics_v4/feature_provenance.json`` (+ incomplete provenance)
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

from lensed_agn.fits_io import BANDS, read_image, read_image_fast  # noqa: E402
from lensed_agn.lens_features_v4 import (  # noqa: E402
    MULTIBAND_REQUIRED_NAMES,
    V4_FEATURE_NAMES,
    extract_batch_features_v4,
    extract_batch_features_v4_masked,
    feature_schema_hash_v4,
)
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402

METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
)
INCOMPLETE_METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
    "n_bands",
    "band_mask",
)


def _check_feature_matrix(
    df: pd.DataFrame, allow_nan: bool, expected_rows: int
) -> None:
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df["object_id"].isna().any() or df["object_id"].duplicated().any():
        raise ValueError("object_id must be non-null and unique")
    missing = [c for c in V4_FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing v4 feature columns: {missing[:5]}")
    matrix = df.loc[:, list(V4_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if np.isinf(matrix).any():
        bad = [V4_FEATURE_NAMES[i] for i in np.where(np.isinf(matrix).any(axis=0))[0]]
        raise ValueError(f"Infinite feature columns: {bad}")
    if not allow_nan and not np.isfinite(matrix).all():
        bad = [
            V4_FEATURE_NAMES[i]
            for i in np.where(~np.isfinite(matrix).all(axis=0))[0]
        ]
        raise ValueError(f"Non-finite feature columns: {bad}")


def extract_complete_v4(
    manifest_path: Path,
    h5_path: Path,
    batch_size: int = 256,
    max_objects: int | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract v4 features for complete five-band objects stored in HDF5."""
    t0 = time.perf_counter()
    manifest_df = pd.read_parquet(manifest_path)
    complete_df = manifest_df[manifest_df["is_complete_5band"] == True].copy()  # noqa: E712
    meta_lookup = complete_df.set_index("object_id")

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in V4_FEATURE_NAMES}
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
            starts: list[tuple[int, int, list[str]]] = []
            for start in range(0, n_objects, batch_size):
                end = min(start + batch_size, n_objects)
                batch_ids = object_ids[start:end]
                images = image_ds[start:end]
                if executor is not None:
                    pending.append(executor.submit(extract_batch_features_v4, images))
                    starts.append((start, end, batch_ids))
                    if len(pending) >= max(workers * 4, 8):
                        fut = pending.pop(0)
                        s, e, ids = starts.pop(0)
                        _consume_complete_batch(
                            fut.result(), ids, meta_lookup, chunks, meta_rows
                        )
                        if e % 20480 == 0 or e == n_objects:
                            elapsed = time.perf_counter() - t0
                            print(
                                f"[lens_features_v4] {e:,}/{n_objects:,} objects "
                                f"({elapsed:.1f}s)",
                                flush=True,
                            )
                else:
                    feats = extract_batch_features_v4(images)
                    _consume_complete_batch(
                        feats, batch_ids, meta_lookup, chunks, meta_rows
                    )
                    if end % 20480 == 0 or end == n_objects:
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[lens_features_v4] {end:,}/{n_objects:,} objects "
                            f"({elapsed:.1f}s)",
                            flush=True,
                        )
            while pending:
                fut = pending.pop(0)
                s, e, ids = starts.pop(0)
                _consume_complete_batch(
                    fut.result(), ids, meta_lookup, chunks, meta_rows
                )
                if e % 20480 == 0 or e == n_objects:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[lens_features_v4] {e:,}/{n_objects:,} objects "
                        f"({elapsed:.1f}s)",
                        flush=True,
                    )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    meta_df = pd.DataFrame(meta_rows, columns=list(METADATA_COLUMNS))
    feature_df = pd.DataFrame(
        {name: np.concatenate(chunks[name]) for name in V4_FEATURE_NAMES}
    )
    df = pd.concat([meta_df, feature_df], axis=1)
    _check_feature_matrix(df, allow_nan=False, expected_rows=n_objects)

    # Determinism check on the first 8 objects.
    n_check = min(8, n_objects)
    with h5py.File(h5_path, "r") as hf:
        first = hf["images"][:n_check]
    re_feats = extract_batch_features_v4(first)
    reference = df.iloc[:n_check]
    max_diff = 0.0
    for name in V4_FEATURE_NAMES:
        diff = float(
            np.max(np.abs(re_feats[name] - reference[name].to_numpy(dtype=np.float64)))
        )
        max_diff = max(max_diff, diff)
    if max_diff > 1e-4:
        raise RuntimeError(f"Determinism check failed: max feature difference {max_diff}")

    group_counts = meta_df.groupby(["pipeline_code", "class_code"]).size()
    info: dict[str, Any] = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(n_objects),
        "h5_total_objects": int(n_total),
        "n_features": len(V4_FEATURE_NAMES),
        "feature_schema_hash": feature_schema_hash_v4(),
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


def _consume_complete_batch(
    feats: dict[str, np.ndarray],
    batch_ids: list[str],
    meta_lookup: pd.DataFrame,
    chunks: dict[str, list[np.ndarray]],
    meta_rows: list[dict[str, Any]],
) -> None:
    for name in V4_FEATURE_NAMES:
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


def _read_band_job(job: tuple[Path]) -> tuple[np.ndarray, bool]:
    (path,) = job
    try:
        return read_image_fast(path), False
    except (ValueError, OSError):
        return read_image(path), True


def _load_incomplete_batch(
    batch_df: pd.DataFrame,
    executor: ThreadPoolExecutor | None,
    fallback_counter: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    size = len(batch_df)
    images = np.zeros((size, len(BANDS), 41, 41), dtype=np.float32)
    mask = np.zeros((size, len(BANDS)), dtype=bool)
    jobs: list[tuple[Path]] = []
    locations: list[tuple[int, int, str, str]] = []
    for batch_index, row in enumerate(batch_df.itertuples(index=False)):
        for band_index, band in enumerate(BANDS):
            value = getattr(row, f"path_{band}")
            if not isinstance(value, str) or pd.isna(value):
                continue
            path = Path(value)
            if not path.is_absolute():
                path = Path.cwd() / path
            jobs.append((path,))
            locations.append((batch_index, band_index, band, str(row.object_id)))
    if executor is not None:
        loaded = list(executor.map(_read_band_job, jobs))
    else:
        loaded = [_read_band_job(job) for job in jobs]
    for (batch_index, band_index, band, object_id), (image, used_fallback) in zip(
        locations, loaded
    ):
        if used_fallback:
            fallback_counter[0] += 1
        if image.shape != (41, 41):
            raise ValueError(f"{object_id} band {band} has shape {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError(f"{object_id} band {band} contains non-finite pixels")
        images[batch_index, band_index] = image
        mask[batch_index, band_index] = True
    for batch_index, row in enumerate(batch_df.itertuples(index=False)):
        if int(mask[batch_index].sum()) != int(row.n_bands):
            raise ValueError(
                f"{row.object_id}: manifest n_bands={row.n_bands} but "
                f"{int(mask[batch_index].sum())} paths found"
            )
        observed = sum(
            1 << j for j in range(len(BANDS)) if mask[batch_index, j]
        )
        if int(row.band_mask) != observed:
            raise ValueError(
                f"{row.object_id}: manifest band_mask={row.band_mask} != {observed}"
            )
    return images, mask


def extract_incomplete_v4(
    manifest_path: Path,
    batch_size: int = 256,
    max_objects: int | None = None,
    workers: int = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract masked v4 features for incomplete-band manifest objects."""
    t0 = time.perf_counter()
    manifest_df = pd.read_parquet(manifest_path)
    incomplete_df = manifest_df[manifest_df["is_complete_5band"] == False].copy()  # noqa: E712
    incomplete_df = incomplete_df.reset_index(drop=True)
    if max_objects is not None:
        incomplete_df = incomplete_df.iloc[:max_objects].reset_index(drop=True)
    n_objects = len(incomplete_df)
    if n_objects == 0:
        raise ValueError("No incomplete-band objects found in manifest")

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in V4_FEATURE_NAMES}
    meta_rows: list[dict[str, Any]] = []
    fallback_counter = [0]
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for start in range(0, n_objects, batch_size):
            end = min(start + batch_size, n_objects)
            batch_df = incomplete_df.iloc[start:end]
            images, mask = _load_incomplete_batch(
                batch_df, executor, fallback_counter
            )
            feats = extract_batch_features_v4_masked(images, mask)
            for name in V4_FEATURE_NAMES:
                values = feats[name]
                if np.isinf(values).any():
                    raise RuntimeError(
                        f"Infinite values in feature {name} (masked extraction)"
                    )
                chunks[name].append(values.astype(np.float32))
            for row in batch_df.itertuples(index=False):
                meta_rows.append(
                    {
                        "object_id": str(row.object_id),
                        "pipeline_code": str(row.pipeline_code),
                        "class_code": str(row.class_code),
                        "label": int(row.target),
                        "n_bands": int(row.n_bands),
                        "band_mask": int(row.band_mask),
                    }
                )
            if end % (batch_size * 20) == 0 or end == n_objects:
                elapsed = time.perf_counter() - t0
                print(
                    f"[lens_features_v4_incomplete] {end:,}/{n_objects:,} "
                    f"objects ({elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    meta_df = pd.DataFrame(meta_rows, columns=list(INCOMPLETE_METADATA_COLUMNS))
    feature_df = pd.DataFrame(
        {name: np.concatenate(chunks[name]) for name in V4_FEATURE_NAMES}
    )
    df = pd.concat([meta_df, feature_df], axis=1)
    _check_feature_matrix(df, allow_nan=True, expected_rows=n_objects)

    # Missing bands must produce NaN in every multi-band-required feature, and
    # objects with >= 2 bands must have finite multi-band-required features.
    one_band = df["n_bands"].to_numpy() < 2
    if one_band.any():
        sub = df.loc[one_band, list(MULTIBAND_REQUIRED_NAMES)].to_numpy(dtype=float)
        if not np.isnan(sub).all():
            raise RuntimeError("Expected NaN multiband features for single-band objects")
    two_plus = df["n_bands"].to_numpy() >= 2
    if two_plus.any():
        sub = df.loc[two_plus, list(V4_FEATURE_NAMES)].to_numpy(dtype=float)
        if not np.isfinite(sub).all():
            raise RuntimeError("Expected finite v4 features for objects with >=2 bands")

    # Determinism check on the first 8 objects.
    n_check = min(8, n_objects)
    check_df = incomplete_df.iloc[:n_check]
    images, mask = _load_incomplete_batch(check_df, None, [0])
    re_feats = extract_batch_features_v4_masked(images, mask)
    max_diff = 0.0
    for name in V4_FEATURE_NAMES:
        original = df[name].iloc[:n_check].to_numpy(dtype=np.float64)
        repeated = re_feats[name]
        if not np.array_equal(np.isnan(original), np.isnan(repeated)):
            raise RuntimeError(f"NaN pattern changed between repeated runs for {name}")
        both_nan = np.isnan(original) & np.isnan(repeated)
        if (~both_nan).any():
            max_diff = max(
                max_diff,
                float(np.max(np.abs(original[~both_nan] - repeated[~both_nan]))),
            )
    if max_diff > 1e-4:
        raise RuntimeError(f"Determinism check failed: max diff {max_diff}")

    counts = meta_df.groupby(["pipeline_code", "class_code"]).size()
    matrix = df.loc[:, list(V4_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    info: dict[str, Any] = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(n_objects),
        "n_features": len(V4_FEATURE_NAMES),
        "feature_schema_hash": feature_schema_hash_v4(),
        "determinism_max_abs_diff": max_diff,
        "astropy_fallback_files": int(fallback_counter[0]),
        "workers": int(workers),
        "metadata_counts": {
            f"{pipeline}_{cls}": int(count)
            for (pipeline, cls), count in counts.items()
        },
        "n_bands_histogram": {
            str(int(k)): int(v)
            for k, v in meta_df["n_bands"].value_counts().sort_index().items()
        },
        "nan_fraction_overall": float(np.isnan(matrix).mean()),
    }
    return df, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract v4 lens features.")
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
        "--subset",
        choices=("complete", "incomplete", "all"),
        default="complete",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed_v3/lens_features_v4.parquet"),
    )
    parser.add_argument(
        "--incomplete-output",
        type=Path,
        default=Path("data/processed_v3/lens_features_v4_incomplete.parquet"),
    )
    parser.add_argument(
        "--merged-output",
        type=Path,
        default=Path("data/processed_v3/lens_features_v4_all.parquet"),
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("reports/lens_physics_v4/feature_provenance.json"),
    )
    parser.add_argument(
        "--incomplete-provenance",
        type=Path,
        default=Path("reports/lens_physics_v4/incomplete_feature_provenance.json"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--incomplete-workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    if args.subset in ("complete", "all"):
        df, info = extract_complete_v4(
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
        args.provenance.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        print(
            f"Saved {len(df):,} rows x {len(V4_FEATURE_NAMES)} v4 features to {args.output}"
        )

    if args.subset in ("incomplete", "all"):
        inc_df, inc_info = extract_incomplete_v4(
            args.manifest,
            batch_size=args.batch_size,
            max_objects=args.max_objects,
            workers=args.incomplete_workers,
        )
        args.incomplete_output.parent.mkdir(parents=True, exist_ok=True)
        inc_df.to_parquet(args.incomplete_output, index=False)
        inc_prov = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit(ROOT),
            "environment": environment_versions(),
            "output_parquet": str(args.incomplete_output),
            "output_size_bytes": int(args.incomplete_output.stat().st_size),
            "total_runtime_seconds": round(time.perf_counter() - t0, 2),
            **inc_info,
        }
        args.incomplete_provenance.write_text(
            json.dumps(inc_prov, indent=2), encoding="utf-8"
        )
        print(
            f"Saved {len(inc_df):,} rows x {len(V4_FEATURE_NAMES)} v4 masked "
            f"features to {args.incomplete_output}"
        )
        if args.subset == "all" and args.max_objects is None:
            full_mask = (1 << len(BANDS)) - 1
            complete_part = df.assign(
                is_complete_5band=True,
                n_bands=len(BANDS),
                band_mask=full_mask,
            )
            incomplete_part = inc_df.assign(is_complete_5band=False)
            merged = pd.concat([complete_part, incomplete_part], ignore_index=True)
            merged = merged[
                [
                    "object_id",
                    "pipeline_code",
                    "class_code",
                    "label",
                    "is_complete_5band",
                    "n_bands",
                    "band_mask",
                    *V4_FEATURE_NAMES,
                ]
            ]
            merged.to_parquet(args.merged_output, index=False)
            print(f"Merged all-object v4 table -> {args.merged_output}")

    print(f"v4 extraction done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
