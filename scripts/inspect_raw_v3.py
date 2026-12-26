"""Scalable, resumable dataset inspection script for data/raw/all_data (raw_v3).

This script implements three independent, memory-bounded stages:
  1. inventory: Recursively inventories files, extensions, sizes, filename
     patterns, object/pipeline/class/band counts, and missing/duplicate bands
     using a compact bitmask per object (never storing all file paths in RAM).
  2. fits: Streams FITS files to check HDU counts, dimensions, dtypes, header
     keywords, BAND consistency, NaN/Inf/constant/empty images, and corrupted
     files, with checkpoint/resume support.
  3. compare: Compares raw_v3 against the existing raw_v2 manifest for object ID
     overlap, exact file overlap (SHA-256 on matching filenames), and counts.

Original raw data is strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterator

from astropy.io import fits
import numpy as np
import pandas as pd


EXPECTED_BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")
BAND_BIT: dict[str, int] = {b: 1 << idx for idx, b in enumerate(EXPECTED_BANDS)}
FULL_BAND_MASK: int = (1 << len(EXPECTED_BANDS)) - 1  # 0b11111 == 31

# Primary candidate pattern observed in raw_v2 / initial listing of raw_v3.
CANDIDATE_PATTERN = re.compile(
    r"^(?P<pipeline>[A-Za-z0-9]+)_(?P<class_code>[A-Za-z])(?P<sim_id>\d+)_(?P<band>[A-Za-z0-9]+)\.fits$",
    re.IGNORECASE,
)

# Fallback generic pattern: <prefix>_<obj_code>_<band>.fits
GENERIC_UNDERSCORE_PATTERN = re.compile(
    r"^(?P<prefix>[^_]+)_(?P<obj_code>.+)_(?P<band>[^_.]+)\.fits$",
    re.IGNORECASE,
)


def iter_files_scandir(root_dir: Path) -> Iterator[tuple[str, str, int]]:
    """Recursively yield (full_path, filename, size_bytes) using os.scandir.

    Using an explicit stack with os.scandir is significantly faster and uses
    far less memory than Path.rglob() on directories with ~1M files.

    Args:
        root_dir: Root directory to traverse.

    Yields:
        Tuples of (full_path_str, entry_name, file_size_bytes).
    """
    stack = [str(root_dir)]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    stat = entry.stat(follow_symlinks=False)
                    yield entry.path, entry.name, stat.st_size


def derive_filename_pattern(filename: str) -> str:
    """Generalize a filename into a structural template without assuming v2 regex.

    Example: 'D1_L00000000_g.fits' -> 'D<NUM>_L<NUM>_<BAND>.fits'
    """
    stem, ext = os.path.splitext(filename)
    parts = stem.split("_")
    generalized: list[str] = []
    for idx, part in enumerate(parts):
        if idx == len(parts) - 1 and part.lower() in EXPECTED_BANDS:
            generalized.append("<BAND>")
        elif re.fullmatch(r"\d+", part):
            generalized.append("<DIGITS>")
        elif re.fullmatch(r"[A-Za-z]+\d+", part):
            prefix = re.match(r"([A-Za-z]+)", part).group(1)  # type: ignore[union-attr]
            generalized.append(f"{prefix}<DIGITS>")
        else:
            generalized.append(part)
    return "_".join(generalized) + ext.lower()


def parse_candidate_filename(filename: str) -> dict[str, str] | None:
    """Parse candidate pipeline, class_code, object_id, and band from a filename.

    Does not hardcode D1/D2 or L/N values; extracts whatever codes appear so
    that unexpected pipelines, classes, or bands are surfaced cleanly.

    Args:
        filename: Base filename (without directory path).

    Returns:
        Dict with keys 'pipeline', 'class_code', 'sim_id', 'object_id', 'band',
        'parser_used', or None if the filename does not match any pattern.
    """
    match = CANDIDATE_PATTERN.match(filename)
    if match:
        pipeline = match.group("pipeline")
        class_code = match.group("class_code")
        sim_id = match.group("sim_id")
        band = match.group("band").lower()
        return {
            "pipeline": pipeline,
            "class_code": class_code,
            "sim_id": sim_id,
            "object_id": f"{pipeline}_{class_code}{sim_id}",
            "band": band,
            "parser_used": "candidate",
        }

    match = GENERIC_UNDERSCORE_PATTERN.match(filename)
    if match:
        prefix = match.group("prefix")
        obj_code = match.group("obj_code")
        band = match.group("band").lower()
        class_code = obj_code[0] if obj_code and obj_code[0].isalpha() else "UNKNOWN"
        return {
            "pipeline": prefix,
            "class_code": class_code,
            "sim_id": obj_code[1:] if len(obj_code) > 1 else obj_code,
            "object_id": f"{prefix}_{obj_code}",
            "band": band,
            "parser_used": "generic_underscore",
        }

    return None


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute lowercase SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def run_inventory(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Run Stage 1 scalable inventory over raw_dir and save inventory.json.

    Tracks per-object band completeness using a 5-bit integer bitmask so RAM
    usage stays modest even for millions of files.
    """
    t0 = time.perf_counter()
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    dir_count = 0
    sample_dirs: list[str] = []
    stack = [str(raw_dir)]

    total_files = 0
    total_size_bytes = 0
    min_size: int | None = None
    max_size: int = 0
    ext_counts: Counter[str] = Counter()
    size_counts: Counter[int] = Counter()
    size_counts_capped = False

    non_fits_samples: list[dict[str, Any]] = []
    first_filenames: list[str] = []
    last_filenames: list[str] = []

    pattern_counts: Counter[str] = Counter()
    pattern_samples: dict[str, list[str]] = defaultdict(list)

    unmatched_count = 0
    unmatched_samples: list[str] = []
    other_band_counts: Counter[str] = Counter()

    files_by_pipeline_class_band: Counter[str] = Counter()
    object_band_mask: dict[str, int] = {}
    object_pipeline_class: dict[str, tuple[str, str]] = {}
    duplicate_band_count = 0
    duplicate_band_samples: list[dict[str, str]] = []

    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    dir_count += 1
                    if len(sample_dirs) < 50:
                        sample_dirs.append(os.path.relpath(entry.path, raw_dir))
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    size = entry.stat(follow_symlinks=False).st_size
                    name = entry.name
                    total_files += 1
                    total_size_bytes += size
                    if min_size is None or size < min_size:
                        min_size = size
                    if size > max_size:
                        max_size = size

                    if len(size_counts) < 500 or size in size_counts:
                        size_counts[size] += 1
                    else:
                        size_counts_capped = True

                    _, ext_raw = os.path.splitext(name)
                    ext = ext_raw.lower() if ext_raw else "<no_ext>"
                    ext_counts[ext] += 1

                    if len(first_filenames) < 20:
                        first_filenames.append(name)
                    if len(last_filenames) >= 20:
                        last_filenames.pop(0)
                    last_filenames.append(name)

                    if ext != ".fits":
                        if len(non_fits_samples) < 50:
                            non_fits_samples.append(
                                {
                                    "relative_path": os.path.relpath(entry.path, raw_dir),
                                    "size_bytes": size,
                                }
                            )
                        continue

                    pat = derive_filename_pattern(name)
                    pattern_counts[pat] += 1
                    if len(pattern_samples[pat]) < 3:
                        pattern_samples[pat].append(name)

                    parsed = parse_candidate_filename(name)
                    if parsed is None:
                        unmatched_count += 1
                        if len(unmatched_samples) < 50:
                            unmatched_samples.append(name)
                        continue

                    pipeline = parsed["pipeline"]
                    class_code = parsed["class_code"]
                    band = parsed["band"]
                    object_id = parsed["object_id"]

                    files_by_pipeline_class_band[f"{pipeline}_{class_code}_{band}"] += 1

                    if band not in BAND_BIT:
                        other_band_counts[band] += 1
                        continue

                    bit = BAND_BIT[band]
                    prev_mask = object_band_mask.get(object_id, 0)
                    if prev_mask & bit:
                        duplicate_band_count += 1
                        if len(duplicate_band_samples) < 50:
                            duplicate_band_samples.append(
                                {"object_id": object_id, "band": band, "file": name}
                            )
                    object_band_mask[object_id] = prev_mask | bit
                    object_pipeline_class[object_id] = (pipeline, class_code)

                    if total_files % 250000 == 0:
                        elapsed = time.perf_counter() - t0
                        print(f"[inventory] Scanned {total_files:,} files ({elapsed:.1f}s)...")

    # Summarize object completeness from compact bitmasks
    objects_by_pipeline_class: Counter[str] = Counter()
    complete_by_pipeline_class: Counter[str] = Counter()
    incomplete_by_pipeline_class: Counter[str] = Counter()
    missing_band_counts: Counter[str] = Counter()
    band_count_histogram: Counter[int] = Counter()
    incomplete_samples: list[dict[str, Any]] = []

    complete_objects = 0
    incomplete_objects = 0

    for obj_id, mask in object_band_mask.items():
        pipeline, class_code = object_pipeline_class[obj_id]
        pc_key = f"{pipeline}_{class_code}"
        objects_by_pipeline_class[pc_key] += 1
        n_bands = mask.bit_count()
        band_count_histogram[n_bands] += 1

        if mask == FULL_BAND_MASK:
            complete_objects += 1
            complete_by_pipeline_class[pc_key] += 1
        else:
            incomplete_objects += 1
            incomplete_by_pipeline_class[pc_key] += 1
            missing = [b for b in EXPECTED_BANDS if not (mask & BAND_BIT[b])]
            for b in missing:
                missing_band_counts[b] += 1
            if len(incomplete_samples) < 50:
                present = [b for b in EXPECTED_BANDS if (mask & BAND_BIT[b])]
                incomplete_samples.append(
                    {
                        "object_id": obj_id,
                        "present_bands": present,
                        "missing_bands": missing,
                    }
                )

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "runtime_seconds": round(elapsed, 2),
        "num_subdirectories": dir_count,
        "sample_subdirectories": sample_dirs,
        "total_files": total_files,
        "extension_counts": dict(ext_counts.most_common()),
        "total_size_bytes": total_size_bytes,
        "total_size_gib": round(total_size_bytes / (1024**3), 3),
        "file_size_min_bytes": int(min_size or 0),
        "file_size_max_bytes": int(max_size),
        "file_size_distribution_capped": size_counts_capped,
        "top_file_sizes_bytes": [
            {"size_bytes": int(sz), "count": int(cnt)}
            for sz, cnt in size_counts.most_common(20)
        ],
        "non_fits_samples": non_fits_samples,
        "representative_filenames": {
            "first_20": first_filenames,
            "last_20": last_filenames,
        },
        "filename_patterns": [
            {"pattern": pat, "count": cnt, "samples": pattern_samples[pat]}
            for pat, cnt in pattern_counts.most_common()
        ],
        "unmatched_filenames_count": unmatched_count,
        "unmatched_filenames_samples": unmatched_samples,
        "other_band_counts": dict(other_band_counts.most_common()),
        "total_objects": len(object_band_mask),
        "complete_5band_objects": complete_objects,
        "incomplete_objects": incomplete_objects,
        "objects_by_pipeline_class": dict(sorted(objects_by_pipeline_class.items())),
        "complete_5band_by_pipeline_class": dict(sorted(complete_by_pipeline_class.items())),
        "incomplete_by_pipeline_class": dict(sorted(incomplete_by_pipeline_class.items())),
        "files_by_pipeline_class_band": dict(sorted(files_by_pipeline_class_band.items())),
        "band_count_histogram": {str(k): v for k, v in sorted(band_count_histogram.items())},
        "missing_band_counts": dict(sorted(missing_band_counts.items())),
        "duplicate_band_count": duplicate_band_count,
        "duplicate_band_samples": duplicate_band_samples,
        "incomplete_object_samples": incomplete_samples,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "inventory.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[inventory] Saved {out_path} in {elapsed:.2f}s")
    return report


def run_fits_integrity(
    raw_dir: Path,
    output_dir: Path,
    sample_limit: int | None = None,
    checkpoint_every: int = 50000,
    resume: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 resumable FITS integrity scan and save fits_integrity.json.

    Args:
        raw_dir: Directory containing FITS files.
        output_dir: Directory where fits_integrity.json and checkpoint are saved.
        sample_limit: Optional maximum number of FITS files to inspect (for quick checks).
        checkpoint_every: Write checkpoint JSON every N files.
        resume: If True, resume from fits_checkpoint.json when present.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "fits_checkpoint.json"

    processed = 0
    hdu_counts: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    header_key_sets: Counter[str] = Counter()
    missing_keyword_counts: Counter[str] = Counter()
    band_mismatch_count = 0
    band_mismatch_samples: list[dict[str, str]] = []
    nan_count = 0
    inf_count = 0
    constant_count = 0
    all_zero_count = 0
    empty_count = 0
    corrupted_count = 0
    corrupted_samples: list[dict[str, str]] = []

    resume_offset = 0
    if resume and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        resume_offset = int(ckpt.get("processed", 0))
        processed = resume_offset
        hdu_counts.update(ckpt.get("hdu_counts", {}))
        shapes.update(ckpt.get("shapes", {}))
        dtypes.update(ckpt.get("dtypes", {}))
        header_key_sets.update(ckpt.get("header_key_sets", {}))
        missing_keyword_counts.update(ckpt.get("missing_keyword_counts", {}))
        band_mismatch_count = int(ckpt.get("band_mismatch_count", 0))
        band_mismatch_samples = ckpt.get("band_mismatch_samples", [])
        nan_count = int(ckpt.get("nan_count", 0))
        inf_count = int(ckpt.get("inf_count", 0))
        constant_count = int(ckpt.get("constant_count", 0))
        all_zero_count = int(ckpt.get("all_zero_count", 0))
        empty_count = int(ckpt.get("empty_count", 0))
        corrupted_count = int(ckpt.get("corrupted_count", 0))
        corrupted_samples = ckpt.get("corrupted_samples", [])
        print(f"[fits] Resuming from checkpoint at {resume_offset:,} files")

    key_checks = ("BAND", "RA_OBJ", "DEC_OBJ", "XCEN", "YCEN", "EXTEND", "COADDYR")
    seen_fits = 0

    for full_path, name, _size in iter_files_scandir(raw_dir):
        if not name.lower().endswith(".fits"):
            continue
        seen_fits += 1
        if seen_fits <= resume_offset:
            continue
        if sample_limit is not None and processed >= sample_limit:
            break

        parsed = parse_candidate_filename(name)
        expected_band = parsed["band"] if parsed else None

        try:
            with fits.open(full_path, memmap=False) as hdul:
                hdu_counts[str(len(hdul))] += 1
                hdu0 = hdul[0]
                header = hdu0.header
                keys_sig = ",".join(header.keys())
                header_key_sets[keys_sig] += 1

                for key in key_checks:
                    if key not in header:
                        missing_keyword_counts[key] += 1

                if "BAND" in header and expected_band is not None:
                    hdr_band = str(header["BAND"]).strip().lower()
                    if hdr_band != expected_band:
                        band_mismatch_count += 1
                        if len(band_mismatch_samples) < 50:
                            band_mismatch_samples.append(
                                {"file": name, "filename_band": expected_band, "header_band": hdr_band}
                            )

                data = hdu0.data
                if data is None or data.size == 0:
                    empty_count += 1
                else:
                    shapes[str(tuple(data.shape))] += 1
                    dtypes[str(data.dtype)] += 1

                    arr = np.asarray(data, dtype=np.float64)
                    if np.isnan(arr).any():
                        nan_count += 1
                    if np.isinf(arr).any():
                        inf_count += 1

                    finite_vals = arr[np.isfinite(arr)]
                    if finite_vals.size == 0:
                        empty_count += 1
                    else:
                        vmin = float(finite_vals.min())
                        vmax = float(finite_vals.max())
                        if vmin == vmax:
                            constant_count += 1
                        if vmin == 0.0 and vmax == 0.0:
                            all_zero_count += 1
        except Exception as exc:  # noqa: BLE001
            corrupted_count += 1
            if len(corrupted_samples) < 50:
                corrupted_samples.append(
                    {"file": name, "error": f"{type(exc).__name__}: {exc}"}
                )

        processed += 1
        if checkpoint_every > 0 and processed % checkpoint_every == 0:
            ckpt_data = {
                "processed": processed,
                "hdu_counts": dict(hdu_counts),
                "shapes": dict(shapes),
                "dtypes": dict(dtypes),
                "header_key_sets": dict(header_key_sets),
                "missing_keyword_counts": dict(missing_keyword_counts),
                "band_mismatch_count": band_mismatch_count,
                "band_mismatch_samples": band_mismatch_samples,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "constant_count": constant_count,
                "all_zero_count": all_zero_count,
                "empty_count": empty_count,
                "corrupted_count": corrupted_count,
                "corrupted_samples": corrupted_samples,
            }
            checkpoint_path.write_text(json.dumps(ckpt_data, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t0
            print(f"[fits] Checkpointed {processed:,} files ({elapsed:.1f}s)...")

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "sample_limit": sample_limit,
        "runtime_seconds": round(elapsed, 2),
        "total_fits_inspected": processed,
        "hdu_counts": dict(hdu_counts.most_common()),
        "image_shapes": dict(shapes.most_common()),
        "image_dtypes": dict(dtypes.most_common()),
        "header_key_sets_count": len(header_key_sets),
        "header_key_sets": [
            {"keys": k.split(","), "count": v}
            for k, v in header_key_sets.most_common(10)
        ],
        "missing_keyword_counts": dict(sorted(missing_keyword_counts.items())),
        "band_mismatch_count": band_mismatch_count,
        "band_mismatch_samples": band_mismatch_samples,
        "nan_files_count": nan_count,
        "inf_files_count": inf_count,
        "constant_files_count": constant_count,
        "all_zero_files_count": all_zero_count,
        "empty_files_count": empty_count,
        "corrupted_files_count": corrupted_count,
        "corrupted_samples": corrupted_samples,
    }

    out_path = output_dir / "fits_integrity.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[fits] Saved {out_path} ({processed:,} files in {elapsed:.2f}s)")
    return report


def run_cross_version_compare(
    raw_dir: Path,
    output_dir: Path,
    v2_manifest_path: Path,
) -> dict[str, Any]:
    """Compare raw_v3 against the existing raw_v2 manifest (Stage 3)."""
    t0 = time.perf_counter()
    if not v2_manifest_path.exists():
        raise FileNotFoundError(f"v2 manifest not found: {v2_manifest_path}")

    v2_df = pd.read_parquet(v2_manifest_path)
    v2_object_ids = set(v2_df["object_id"].astype(str))
    v2_file_sha256: dict[str, str] = {}
    for _, row in v2_df.iterrows():
        for band in EXPECTED_BANDS:
            fname = f"{row['object_id']}_{band}.fits"
            v2_file_sha256[fname] = str(row[f"sha256_{band}"])

    v3_overlapping_objects: set[str] = set()
    v3_exact_file_matches = 0
    v3_hash_mismatches = 0
    v3_hash_mismatch_samples: list[str] = []

    for full_path, name, _size in iter_files_scandir(raw_dir):
        if name in v2_file_sha256:
            parsed = parse_candidate_filename(name)
            if parsed and parsed["object_id"] in v2_object_ids:
                v3_overlapping_objects.add(parsed["object_id"])
            sha = compute_sha256(Path(full_path))
            if sha == v2_file_sha256[name]:
                v3_exact_file_matches += 1
            else:
                v3_hash_mismatches += 1
                if len(v3_hash_mismatch_samples) < 20:
                    v3_hash_mismatch_samples.append(name)

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "v2_manifest_path": str(v2_manifest_path),
        "runtime_seconds": round(elapsed, 2),
        "v2_total_objects": len(v2_object_ids),
        "v2_total_files": len(v2_file_sha256),
        "overlapping_object_ids_count": len(v3_overlapping_objects),
        "exact_filename_and_sha256_matches": v3_exact_file_matches,
        "filename_matches_with_different_sha256": v3_hash_mismatches,
        "hash_mismatch_samples": v3_hash_mismatch_samples,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "cross_version_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[compare] Saved {out_path} in {elapsed:.2f}s")
    return report


def main() -> None:
    """CLI entry point for raw_v3 dataset inspection."""
    parser = argparse.ArgumentParser(description="Scalable dataset inspection for raw_v3.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/all_data"),
        help="Path to raw_v3 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/dataset_audit_v3"),
        help="Output directory for audit JSON reports.",
    )
    parser.add_argument(
        "--v2-manifest",
        type=Path,
        default=Path("archive/data/interim_v2/manifest_v2.parquet"),
        help="Path to archived raw_v2 manifest parquet for Stage 3 comparison.",
    )
    parser.add_argument(
        "--stage",
        choices=("inventory", "fits", "compare", "all"),
        default="inventory",
        help="Which inspection stage(s) to run.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional limit on FITS files inspected in Stage 2.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50000,
        help="Write FITS integrity checkpoint every N files.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint in Stage 2.",
    )
    args = parser.parse_args()

    if args.stage in ("inventory", "all"):
        run_inventory(args.raw_dir, args.output_dir)
    if args.stage in ("fits", "all"):
        run_fits_integrity(
            args.raw_dir,
            args.output_dir,
            sample_limit=args.sample_limit,
            checkpoint_every=args.checkpoint_every,
            resume=not args.no_resume,
        )
    if args.stage in ("compare", "all"):
        run_cross_version_compare(args.raw_dir, args.output_dir, args.v2_manifest)


if __name__ == "__main__":
    main()
