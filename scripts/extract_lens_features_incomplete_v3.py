"""Extract masked physics-informed lens features for 80,947 incomplete objects.

Streams incomplete-band FITS objects from ``manifest_v3.parquet``, reads only
available bands with the validated fast reader (falling back to astropy for any
non-standard file), and calls
``lensed_agn.lens_features.extract_batch_features_masked``.

Output:
  - ``data/processed_v3/lens_features_incomplete_v3.parquet``
  - ``reports/phase12_physics_features/incomplete_feature_provenance.json``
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.fits_io import BANDS, read_image, read_image_fast  # noqa: E402
from lensed_agn.lens_features import (  # noqa: E402
    LENS_FEATURE_NAMES,
    extract_batch_features_masked,
    feature_schema_hash,
)
from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402

METADATA_COLUMNS: tuple[str, ...] = (
    "object_id",
    "pipeline_code",
    "class_code",
    "label",
    "n_bands",
    "band_mask",
)


def _read_band_image_job(job: tuple[int, int, str, str, Path]) -> tuple[np.ndarray, bool]:
    """Read one band image from disk, reporting whether astropy fallback was used."""
    _, _, _, _, path = job
    try:
        return read_image_fast(path), False
    except (ValueError, OSError):
        return read_image(path), True


def _load_object_images(
    row: Any,
    batch_index: int,
    images: np.ndarray,
    mask: np.ndarray,
    fallback_counter: list[int],
) -> None:
    """Read available bands of one manifest row into preallocated batch arrays.

    Paths in the manifest are relative to the repository root, which is the
    current working directory when the script's default arguments are used.
    """
    n_available = 0
    for band_index, band in enumerate(BANDS):
        path_value = getattr(row, f"path_{band}")
        if not isinstance(path_value, str) or pd.isna(path_value):
            continue
        path = Path(path_value)
        if not path.is_absolute():
            path = Path.cwd() / path
        image, used_fallback = _read_band_image_job(
            (batch_index, band_index, band, str(row.object_id), path)
        )
        if used_fallback:
            fallback_counter[0] += 1
        if image.shape != (41, 41):
            raise ValueError(f"{row.object_id} band {band} has shape {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError(f"{row.object_id} band {band} contains non-finite pixels")
        images[batch_index, band_index] = image
        mask[batch_index, band_index] = True
        n_available += 1
    if n_available != int(row.n_bands):
        raise ValueError(
            f"{row.object_id}: manifest n_bands={row.n_bands} but {n_available} paths found"
        )


def _load_batch_images(
    batch_df: pd.DataFrame,
    images: np.ndarray,
    mask: np.ndarray,
    fallback_counter: list[int],
    executor: ThreadPoolExecutor | None,
) -> None:
    """Load every available band of a batch, in parallel when an executor is given.

    Jobs are mapped in a fixed row/band order and written into the preallocated
    arrays on the main thread, so results are independent of thread completion
    order.
    """
    rows = list(batch_df.itertuples(index=False))
    jobs: list[tuple[int, int, str, str, Path]] = []
    for batch_index, row in enumerate(rows):
        for band_index, band in enumerate(BANDS):
            path_value = getattr(row, f"path_{band}")
            if not isinstance(path_value, str) or pd.isna(path_value):
                continue
            path = Path(path_value)
            if not path.is_absolute():
                path = Path.cwd() / path
            jobs.append((batch_index, band_index, band, str(row.object_id), path))
    if executor is not None:
        loaded = list(executor.map(_read_band_image_job, jobs))
    else:
        loaded = [_read_band_image_job(job) for job in jobs]
    for (batch_index, band_index, band, object_id, _), (image, used_fallback) in zip(jobs, loaded):
        if used_fallback:
            fallback_counter[0] += 1
        if image.shape != (41, 41):
            raise ValueError(f"{object_id} band {band} has shape {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError(f"{object_id} band {band} contains non-finite pixels")
        images[batch_index, band_index] = image
        mask[batch_index, band_index] = True
    for batch_index, row in enumerate(rows):
        n_available = int(mask[batch_index].sum())
        if n_available != int(row.n_bands):
            raise ValueError(
                f"{row.object_id}: manifest n_bands={row.n_bands} but {n_available} paths found"
            )


def extract_incomplete_features(
    manifest_path: Path,
    output_path: Path,
    batch_size: int = 256,
    max_objects: int | None = None,
    workers: int = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract masked features for all manifest rows with is_complete_5band == False."""
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_parquet(manifest_path)
    incomplete_df = manifest_df[manifest_df["is_complete_5band"] == False].copy()  # noqa: E712
    incomplete_df = incomplete_df.reset_index(drop=True)
    if max_objects is not None:
        incomplete_df = incomplete_df.iloc[:max_objects].reset_index(drop=True)
    n_objects = len(incomplete_df)
    if n_objects == 0:
        raise ValueError("No incomplete-band objects found in manifest")

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in LENS_FEATURE_NAMES}
    meta_rows: list[dict[str, Any]] = []
    fallback_counter = [0]
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    try:
        for start in range(0, n_objects, batch_size):
            end = min(start + batch_size, n_objects)
            batch_df = incomplete_df.iloc[start:end]
            size = len(batch_df)
            images = np.zeros((size, len(BANDS), 41, 41), dtype=np.float32)
            mask = np.zeros((size, len(BANDS)), dtype=bool)
            _load_batch_images(batch_df, images, mask, fallback_counter, executor)
            for i, row in enumerate(batch_df.itertuples(index=False)):
                expected_mask = int(row.band_mask)
                observed_mask = sum(1 << j for j in range(len(BANDS)) if mask[i, j])
                if expected_mask != observed_mask:
                    raise ValueError(
                        f"{row.object_id}: manifest band_mask={expected_mask} "
                        f"but paths imply {observed_mask}"
                    )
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
            feats = extract_batch_features_masked(images, mask)
            for name in LENS_FEATURE_NAMES:
                values = feats[name]
                if np.isinf(values).any():
                    raise RuntimeError(f"Infinite values in feature {name}")
                chunks[name].append(values.astype(np.float32))
            if end % (batch_size * 20) == 0 or end == n_objects:
                elapsed = time.perf_counter() - t0
                print(
                    f"[incomplete_lens] {end:,}/{n_objects:,} objects ({elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    meta_df = pd.DataFrame(meta_rows, columns=list(METADATA_COLUMNS))
    feature_df = pd.DataFrame(
        {name: np.concatenate(chunks[name]) for name in LENS_FEATURE_NAMES}
    )
    df = pd.concat([meta_df, feature_df], axis=1)

    # Validate schema, row count, and missing-band NaN structure on a sample.
    if len(df) != n_objects or df["object_id"].duplicated().any():
        raise RuntimeError("Incomplete feature table row count/ID validation failed")
    matrix = df.loc[:, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if np.isinf(matrix).any():
        raise RuntimeError("Infinite feature values in incomplete table")
    for band_index, band in enumerate(BANDS):
        missing_band = (df["band_mask"].to_numpy() & (1 << band_index)) == 0
        band_cols = [f"{band}_{suffix}" for suffix in (
            "background", "noise", "peak_snr", "log_flux_r12", "log_flux_r3",
            "radial_frac_0", "ellipticity", "asymmetry",
        )]
        vals = df.loc[missing_band, band_cols].to_numpy(dtype=np.float64)
        if vals.size and not np.isnan(vals).all():
            raise RuntimeError(f"Missing {band} band did not produce NaN per-band features")

    # Determinism check on the first 8 objects.
    n_check = min(8, n_objects)
    check_df = incomplete_df.iloc[:n_check]
    images = np.zeros((n_check, len(BANDS), 41, 41), dtype=np.float32)
    mask = np.zeros((n_check, len(BANDS)), dtype=bool)
    for i, row in enumerate(check_df.itertuples(index=False)):
        _load_object_images(row, i, images, mask, [0])
    re_feats = extract_batch_features_masked(images, mask)
    max_diff = 0.0
    for name in LENS_FEATURE_NAMES:
        original = df[name].iloc[:n_check].to_numpy(dtype=np.float64)
        repeated = re_feats[name]
        both_nan = np.isnan(original) & np.isnan(repeated)
        if not np.array_equal(np.isnan(original), np.isnan(repeated)):
            raise RuntimeError(f"NaN pattern changed between repeated runs for {name}")
        if (~both_nan).any():
            max_diff = max(max_diff, float(np.max(np.abs(original[~both_nan] - repeated[~both_nan]))))
    if max_diff > 1e-4:
        raise RuntimeError(f"Determinism check failed: max diff {max_diff}")

    df.to_parquet(output_path, index=False)
    counts = meta_df.groupby(["pipeline_code", "class_code"]).size()
    info = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_objects": int(n_objects),
        "n_features": len(LENS_FEATURE_NAMES),
        "feature_schema_hash": feature_schema_hash(),
        "determinism_max_abs_diff": max_diff,
        "astropy_fallback_files": int(fallback_counter[0]),
        "workers": int(workers),
        "metadata_counts": {
            f"{pipeline}_{cls}": int(count) for (pipeline, cls), count in counts.items()
        },
        "n_bands_histogram": {
            str(int(k)): int(v) for k, v in meta_df["n_bands"].value_counts().sort_index().items()
        },
        "nan_fraction_overall": float(np.isnan(matrix).mean()),
    }
    return df, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract masked features for incomplete objects.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed_v3/lens_features_incomplete_v3.parquet")
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("reports/phase12_physics_features/incomplete_feature_provenance.json"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df, info = extract_incomplete_features(
        args.manifest, args.output, args.batch_size, args.max_objects, args.workers
    )
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "output_parquet": str(args.output),
        "output_size_bytes": int(args.output.stat().st_size),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "manifest_sha256": sha256_file(args.manifest),
        **info,
    }
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} incomplete objects x {len(LENS_FEATURE_NAMES)} features to {args.output}")


if __name__ == "__main__":
    main()
