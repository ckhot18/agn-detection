"""Inspect the revised small dataset in data/raw_v2/small_dataset.

This standalone audit script inventories all files in data/raw_v2, parses
filenames, reads every FITS file's header and image array, checks five-band
grouping, verifies label/pipeline codes, and runs data quality and duplicate
checks. It never modifies or deletes any raw data.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from astropy.io import fits
import numpy as np


FILENAME_PATTERN = re.compile(r"^(?P<prefix>D\d+)_(?P<obj_code>[A-Za-z0-9]+)_(?P<band>[grizy])\.fits$")


def inventory_directory(root_dir: Path) -> dict[str, Any]:
    """Inventory all files and subdirectories under a root directory.

    Args:
        root_dir: Path to the directory to inspect.

    Returns:
        A dictionary containing directory counts, file extension counts,
        file size statistics, and lists of non-FITS files.

    Notes:
        This function only reads filesystem metadata and does not open files.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Directory not found: {root_dir}")

    dirs: list[str] = []
    files: list[Path] = []
    ext_counts: Counter[str] = Counter()
    sizes: list[int] = []
    non_fits_files: list[dict[str, Any]] = []

    for path in sorted(root_dir.rglob("*")):
        rel = str(path.relative_to(root_dir))
        if path.is_dir():
            dirs.append(rel)
        elif path.is_file():
            files.append(path)
            ext = path.suffix.lower() or "<no_ext>"
            ext_counts[ext] += 1
            size = path.stat().st_size
            sizes.append(size)
            if ext != ".fits":
                non_fits_files.append({"relative_path": rel, "size_bytes": size})

    return {
        "root_dir": str(root_dir),
        "num_subdirectories": len(dirs),
        "subdirectories": dirs,
        "num_files": len(files),
        "extension_counts": dict(ext_counts),
        "total_size_bytes": int(sum(sizes)),
        "file_size_min_bytes": int(min(sizes)) if sizes else 0,
        "file_size_max_bytes": int(max(sizes)) if sizes else 0,
        "unique_file_sizes_bytes": sorted(set(sizes)),
        "non_fits_files": non_fits_files,
        "fits_paths": [p for p in files if p.suffix.lower() == ".fits"],
    }


def inspect_zip_archive(zip_path: Path) -> dict[str, Any]:
    """Inspect a zip archive without extracting it.

    Args:
        zip_path: Path to the .zip archive.

    Returns:
        Summary of archive existence, size, member count, and sample names.
    """
    if not zip_path.exists():
        return {"exists": False, "path": str(zip_path)}

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        non_fits = [n for n in names if not n.lower().endswith(".fits") and not n.endswith("/")]
        return {
            "exists": True,
            "path": str(zip_path),
            "size_bytes": zip_path.stat().st_size,
            "num_entries": len(names),
            "num_fits_entries": sum(1 for n in names if n.lower().endswith(".fits")),
            "non_fits_entries": non_fits[:50],
            "sample_entries": names[:10],
        }


def parse_fits_filename(filename: str) -> dict[str, str] | None:
    """Parse a FITS filename into prefix, object code, class letter, and band.

    Expected pattern: <prefix>_<obj_code>_<band>.fits (e.g., D1_L00000000_g.fits).

    Args:
        filename: Base filename (without directory path).

    Returns:
        Parsed fields dict, or None if the filename does not match the pattern.
    """
    match = FILENAME_PATTERN.match(filename)
    if not match:
        return None
    prefix = match.group("prefix")
    obj_code = match.group("obj_code")
    band = match.group("band")
    # Class letter is the leading character of obj_code if alphabetic (e.g. L or N)
    class_code = obj_code[0] if obj_code and obj_code[0].isalpha() else "UNKNOWN"
    object_id = f"{prefix}_{obj_code}"
    return {
        "prefix": prefix,
        "obj_code": obj_code,
        "object_id": object_id,
        "class_code": class_code,
        "band": band,
    }


def inspect_all_fits(fits_paths: list[Path]) -> dict[str, Any]:
    """Read every FITS file to verify structure, headers, grouping, and quality.

    Args:
        fits_paths: List of paths to .fits files.

    Returns:
        A comprehensive dictionary of structural, grouping, metadata,
        numerical, and duplicate-detection findings.

    Notes:
        Original FITS files are opened read-only and never modified.
    """
    corrupted_files: list[dict[str, str]] = []
    unmatched_filenames: list[str] = []
    hdu_counts: Counter[int] = Counter()
    shapes: Counter[tuple[int, ...]] = Counter()
    dtypes: Counter[str] = Counter()

    # Track header keys across all files and sample full headers
    header_key_sets: Counter[tuple[str, ...]] = Counter()
    header_value_samples: dict[str, Counter[str]] = defaultdict(Counter)
    sample_headers: dict[str, str] = {}

    # Grouping by object_id
    object_bands: dict[str, dict[str, Path]] = defaultdict(dict)
    duplicate_band_files: list[dict[str, str]] = []
    obj_code_to_prefixes: dict[str, set[str]] = defaultdict(set)

    # Quality metrics
    nan_files: list[str] = []
    inf_files: list[str] = []
    constant_files: list[str] = []
    all_zero_files: list[str] = []

    # Duplicate detection via MD5 of raw image bytes
    image_hash_to_files: dict[str, list[str]] = defaultdict(list)
    object_band_hashes: dict[str, dict[str, str]] = defaultdict(dict)

    # Per-(prefix, class_code, band) numerical summaries
    group_stats: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)

    for path in fits_paths:
        parsed = parse_fits_filename(path.name)
        if parsed is None:
            unmatched_filenames.append(path.name)
            prefix, class_code, band, object_id = "UNMATCHED", "UNMATCHED", "UNMATCHED", path.stem
        else:
            prefix = parsed["prefix"]
            class_code = parsed["class_code"]
            band = parsed["band"]
            object_id = parsed["object_id"]
            obj_code_to_prefixes[parsed["obj_code"]].add(prefix)

            if band in object_bands[object_id]:
                duplicate_band_files.append(
                    {"object_id": object_id, "band": band, "file": path.name}
                )
            object_bands[object_id][band] = path

        try:
            with fits.open(path, memmap=False) as hdul:
                hdu_counts[len(hdul)] += 1
                hdu0 = hdul[0]
                header = hdu0.header
                keys_tuple = tuple(header.keys())
                header_key_sets[keys_tuple] += 1

                # Record sample full header for the first seen (prefix, class_code)
                sample_key = f"{prefix}_{class_code}_{band}"
                if f"{prefix}_{class_code}" not in sample_headers and band == "g":
                    sample_headers[f"{prefix}_{class_code}"] = header.tostring(sep="\n")
                elif len(sample_headers) < 6 and sample_key not in sample_headers:
                    sample_headers[sample_key] = header.tostring(sep="\n")

                for k, v in header.items():
                    if k not in ("COMMENT", "HISTORY", ""):
                        if len(header_value_samples[k]) < 25:
                            header_value_samples[k][repr(v)] += 1

                data = hdu0.data
                if data is None:
                    corrupted_files.append({"file": path.name, "error": "Primary HDU data is None"})
                    continue

                shapes[tuple(data.shape)] += 1
                dtypes[str(data.dtype)] += 1

                arr = np.asarray(data, dtype=np.float64)
                n_nan = int(np.isnan(arr).sum())
                n_inf = int(np.isinf(arr).sum())
                if n_nan > 0:
                    nan_files.append(path.name)
                if n_inf > 0:
                    inf_files.append(path.name)

                finite_vals = arr[np.isfinite(arr)]
                if finite_vals.size == 0:
                    constant_files.append(path.name)
                else:
                    vmin = float(finite_vals.min())
                    vmax = float(finite_vals.max())
                    if vmin == vmax:
                        constant_files.append(path.name)
                    if vmin == 0.0 and vmax == 0.0:
                        all_zero_files.append(path.name)

                    group_stats[(prefix, class_code, band)].append(
                        {
                            "min": vmin,
                            "max": vmax,
                            "mean": float(finite_vals.mean()),
                            "median": float(np.median(finite_vals)),
                            "std": float(finite_vals.std()),
                            "p01": float(np.percentile(finite_vals, 1)),
                            "p99": float(np.percentile(finite_vals, 99)),
                        }
                    )

                img_hash = hashlib.md5(np.ascontiguousarray(data).tobytes()).hexdigest()
                image_hash_to_files[img_hash].append(path.name)
                object_band_hashes[object_id][band] = img_hash

        except Exception as exc:  # noqa: BLE001
            corrupted_files.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})

    # Analyze 5-band completeness
    expected_bands = {"g", "r", "i", "z", "y"}
    complete_objects = 0
    incomplete_objects: list[dict[str, Any]] = []
    prefix_class_counts: Counter[tuple[str, str]] = Counter()

    for obj_id, bands_dict in object_bands.items():
        prefix, obj_code = obj_id.split("_", 1)
        class_code = obj_code[0] if obj_code and obj_code[0].isalpha() else "UNKNOWN"
        prefix_class_counts[(prefix, class_code)] += 1

        present = set(bands_dict.keys())
        if present == expected_bands:
            complete_objects += 1
        else:
            incomplete_objects.append(
                {
                    "object_id": obj_id,
                    "present_bands": sorted(present),
                    "missing_bands": sorted(expected_bands - present),
                }
            )

    # Check object-code collisions across prefixes (e.g. D1_L00000000 vs D2_L00000000)
    colliding_obj_codes = {
        code: sorted(prefixes)
        for code, prefixes in obj_code_to_prefixes.items()
        if len(prefixes) > 1
    }

    # Check duplicate 2D images and duplicate 5-band objects
    duplicate_images = {
        h: files for h, files in image_hash_to_files.items() if len(files) > 1
    }
    object_full_hash_to_ids: dict[str, list[str]] = defaultdict(list)
    for obj_id, b_hashes in object_band_hashes.items():
        if set(b_hashes.keys()) == expected_bands:
            concat = "|".join(b_hashes[b] for b in ("g", "r", "i", "z", "y"))
            full_hash = hashlib.md5(concat.encode("utf-8")).hexdigest()
            object_full_hash_to_ids[full_hash].append(obj_id)

    duplicate_objects = {
        h: ids for h, ids in object_full_hash_to_ids.items() if len(ids) > 1
    }

    # Summarize group_stats
    summarized_group_stats: dict[str, dict[str, float]] = {}
    for (prefix, class_code, band), items in sorted(group_stats.items()):
        key = f"{prefix}_{class_code}_{band}"
        summarized_group_stats[key] = {
            "count": len(items),
            "global_min": float(min(x["min"] for x in items)),
            "global_max": float(max(x["max"] for x in items)),
            "median_of_medians": float(np.median([x["median"] for x in items])),
            "median_of_stds": float(np.median([x["std"] for x in items])),
            "median_p01": float(np.median([x["p01"] for x in items])),
            "median_p99": float(np.median([x["p99"] for x in items])),
        }

    return {
        "total_fits_inspected": len(fits_paths),
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:20],
        "unmatched_filenames_count": len(unmatched_filenames),
        "unmatched_filenames": unmatched_filenames[:20],
        "hdu_counts": {str(k): v for k, v in hdu_counts.items()},
        "image_shapes": {str(k): v for k, v in shapes.items()},
        "image_dtypes": dict(dtypes),
        "header_key_sets_count": len(header_key_sets),
        "header_key_sets": [
            {"keys": list(k), "count": v} for k, v in header_key_sets.most_common(10)
        ],
        "header_value_samples": {
            k: dict(v.most_common(10)) for k, v in sorted(header_value_samples.items())
        },
        "sample_headers": sample_headers,
        "total_objects": len(object_bands),
        "complete_5band_objects": complete_objects,
        "incomplete_objects_count": len(incomplete_objects),
        "incomplete_objects": incomplete_objects[:20],
        "duplicate_band_files": duplicate_band_files[:20],
        "prefix_class_object_counts": {
            f"{p}_{c}": count for (p, c), count in sorted(prefix_class_counts.items())
        },
        "colliding_obj_codes_across_prefixes_count": len(colliding_obj_codes),
        "colliding_obj_codes_sample": dict(list(colliding_obj_codes.items())[:10]),
        "nan_files_count": len(nan_files),
        "inf_files_count": len(inf_files),
        "constant_files_count": len(constant_files),
        "all_zero_files_count": len(all_zero_files),
        "duplicate_2d_images_groups_count": len(duplicate_images),
        "duplicate_2d_images_sample": dict(list(duplicate_images.items())[:10]),
        "duplicate_5band_objects_groups_count": len(duplicate_objects),
        "duplicate_5band_objects_sample": dict(list(duplicate_objects.items())[:10]),
        "group_numerical_stats": summarized_group_stats,
    }


def main() -> None:
    """Run the full raw_v2 dataset inspection and save a JSON summary."""
    raw_v2_dir = Path("data/raw_v2")
    extracted_dir = raw_v2_dir / "small_dataset"
    zip_path = raw_v2_dir / "small_dataset.zip"

    inv = inventory_directory(extracted_dir)
    zip_info = inspect_zip_archive(zip_path)
    fits_paths = inv.pop("fits_paths")
    fits_summary = inspect_all_fits(fits_paths)

    report = {
        "inventory": inv,
        "zip_archive": zip_info,
        "fits_analysis": fits_summary,
    }

    out_dir = Path("reports/dataset_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "raw_v2_inspection_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved inspection summary to {out_path}")
    print(f"Total FITS files: {fits_summary['total_fits_inspected']}")
    print(f"Total objects: {fits_summary['total_objects']}")
    print(f"Complete 5-band objects: {fits_summary['complete_5band_objects']}")
    print(f"Prefix/class counts: {fits_summary['prefix_class_object_counts']}")
    print(f"Corrupted: {fits_summary['corrupted_files_count']}, NaN: {fits_summary['nan_files_count']}, Inf: {fits_summary['inf_files_count']}, Constant: {fits_summary['constant_files_count']}")
    print(f"Duplicate 2D image groups: {fits_summary['duplicate_2d_images_groups_count']}, Duplicate 5-band object groups: {fits_summary['duplicate_5band_objects_groups_count']}")


if __name__ == "__main__":
    main()
