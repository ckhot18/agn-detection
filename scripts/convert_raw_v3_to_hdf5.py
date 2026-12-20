"""Convert raw_v3 FITS images into chunked float32 HDF5 and validate against FITS.

Reads data/interim_v3/manifest_v3.parquet, streams FITS images in batches,
writes chunked LZF-compressed float32 HDF5 (data/processed_v3/images_v3.h5),
and validates random samples against the original float64 FITS files.

Original raw FITS files are strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import h5py
import numpy as np
import pandas as pd


BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")


def convert_manifest_to_hdf5(
    manifest_path: Path,
    output_h5_path: Path,
    project_root: Path,
    complete_only: bool = True,
    chunk_size: int = 64,
    batch_size: int = 512,
    max_objects: int | None = None,
) -> dict[str, Any]:
    """Convert manifest_v3 objects into a chunked float32 HDF5 archive.

    Args:
        manifest_path: Path to manifest_v3.parquet.
        output_h5_path: Output HDF5 file path.
        project_root: Repository root for resolving relative FITS paths.
        complete_only: If True, convert only complete 5-band objects.
        chunk_size: HDF5 chunk size along the object axis.
        batch_size: Number of objects to buffer before writing to HDF5.
        max_objects: Optional cap on number of objects (for testing).

    Returns:
        Summary dictionary with counts, timing, and output file size.
    """
    t0 = time.perf_counter()
    df = pd.read_parquet(manifest_path)
    if complete_only:
        df = df[df["is_complete_5band"]].reset_index(drop=True)
    if max_objects is not None:
        df = df.iloc[:max_objects].reset_index(drop=True)

    n_obj = len(df)
    if n_obj == 0:
        raise ValueError("No objects selected for conversion.")

    output_h5_path.parent.mkdir(parents=True, exist_ok=True)
    proj_root_resolved = project_root.resolve()

    with h5py.File(output_h5_path, "w") as hf:
        hf.attrs["dataset_version"] = "raw_v3"
        hf.attrs["bands"] = list(BANDS)
        hf.attrs["created_at"] = datetime.now(timezone.utc).isoformat()
        hf.attrs["complete_only"] = bool(complete_only)

        img_ds = hf.create_dataset(
            "images",
            shape=(n_obj, len(BANDS), 41, 41),
            dtype="float32",
            chunks=(min(chunk_size, n_obj), len(BANDS), 41, 41),
            compression="lzf",
        )
        dt_str = h5py.string_dtype(encoding="utf-8")
        id_ds = hf.create_dataset("object_id", shape=(n_obj,), dtype=dt_str)
        id_ds[:] = df["object_id"].astype(str).tolist()

        for start in range(0, n_obj, batch_size):
            end = min(start + batch_size, n_obj)
            batch_arr = np.full((end - start, len(BANDS), 41, 41), np.nan, dtype=np.float32)

            for local_idx, row in enumerate(df.iloc[start:end].itertuples(index=False)):
                for b_idx, band in enumerate(BANDS):
                    rel_path = getattr(row, f"path_{band}")
                    if rel_path is None or pd.isna(rel_path):
                        continue
                    fits_path = proj_root_resolved / str(rel_path)
                    with fits.open(fits_path, memmap=False) as hdul:
                        batch_arr[local_idx, b_idx] = np.asarray(hdul[0].data, dtype=np.float32)

            img_ds[start:end] = batch_arr
            if end % 10000 == 0 or end == n_obj:
                elapsed = time.perf_counter() - t0
                print(f"[convert] Wrote {end:,} / {n_obj:,} objects ({elapsed:.1f}s)...")

    elapsed = time.perf_counter() - t0
    size_bytes = output_h5_path.stat().st_size
    return {
        "runtime_seconds": round(elapsed, 2),
        "objects_written": n_obj,
        "complete_only": complete_only,
        "output_h5_path": str(output_h5_path),
        "output_size_bytes": size_bytes,
        "output_size_gib": round(size_bytes / (1024**3), 3),
    }


def validate_hdf5_against_fits(
    h5_path: Path,
    manifest_path: Path,
    project_root: Path,
    sample_size: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate HDF5 float32 arrays against original float64 FITS files."""
    t0 = time.perf_counter()
    df = pd.read_parquet(manifest_path).set_index("object_id")
    proj_root_resolved = project_root.resolve()

    rng = np.random.default_rng(seed)
    max_abs_diff = 0.0
    checked_bands = 0
    nan_count = 0

    with h5py.File(h5_path, "r") as hf:
        img_ds = hf["images"]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["object_id"][:]]
        n_obj = len(h5_ids)
        assert img_ds.shape == (n_obj, len(BANDS), 41, 41), f"Unexpected shape: {img_ds.shape}"
        assert img_ds.dtype == np.float32, f"Unexpected dtype: {img_ds.dtype}"

        k = min(sample_size, n_obj)
        indices = sorted(rng.choice(n_obj, size=k, replace=False).tolist())

        for idx in indices:
            oid = h5_ids[idx]
            row = df.loc[oid]
            h5_obj = img_ds[idx]
            for b_idx, band in enumerate(BANDS):
                rel_path = row[f"path_{band}"]
                if rel_path is None or pd.isna(rel_path):
                    assert np.isnan(h5_obj[b_idx]).all()
                    continue
                with fits.open(proj_root_resolved / str(rel_path), memmap=False) as hdul:
                    orig_f64 = np.asarray(hdul[0].data, dtype=np.float64)
                    orig_f32 = orig_f64.astype(np.float32)
                    assert np.array_equal(h5_obj[b_idx], orig_f32), f"Mismatch at {oid} {band}"
                    diff = float(np.max(np.abs(orig_f64 - h5_obj[b_idx].astype(np.float64))))
                    if diff > max_abs_diff:
                        max_abs_diff = diff
                    if np.isnan(h5_obj[b_idx]).any():
                        nan_count += 1
                    checked_bands += 1

    return {
        "validation_runtime_seconds": round(time.perf_counter() - t0, 2),
        "sampled_objects": k,
        "checked_band_images": checked_bands,
        "max_abs_diff_f64_vs_f32": max_abs_diff,
        "nan_band_images": nan_count,
        "status": "PASSED",
    }


def main() -> None:
    """CLI entry point for HDF5 conversion and validation."""
    parser = argparse.ArgumentParser(description="Convert raw_v3 FITS to chunked float32 HDF5.")
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--output-h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/dataset_audit_v3/conversion_validation.json"),
    )
    parser.add_argument("--include-incomplete", action="store_true")
    parser.add_argument("--sample-size", type=int, default=100)
    args = parser.parse_args()

    conv = convert_manifest_to_hdf5(
        manifest_path=args.manifest,
        output_h5_path=args.output_h5,
        project_root=Path.cwd(),
        complete_only=not args.include_incomplete,
    )
    val = validate_hdf5_against_fits(
        h5_path=args.output_h5,
        manifest_path=args.manifest,
        project_root=Path.cwd(),
        sample_size=args.sample_size,
    )
    report = {"conversion": conv, "validation": val}
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
