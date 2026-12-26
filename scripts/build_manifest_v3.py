"""Build raw_v3 object-level manifest, file audit, missing-band & v2-overlap reports.

Outputs:
  - data/interim_v3/manifest_v3.parquet
  - data/interim_v3/manifest_v3.csv
  - data/interim_v3/file_audit_v3.parquet
  - reports/dataset_audit_v3/missing_band_analysis.json
  - reports/dataset_audit_v3/cross_version_detailed.json

Original raw data is strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from astropy.io import fits
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.leakage import attach_leakage_groups  # noqa: E402

from scripts.inspect_raw_v3 import (
    BAND_BIT,
    EXPECTED_BANDS,
    FULL_BAND_MASK,
    compute_sha256,
    iter_files_scandir,
    parse_candidate_filename,
)


LABEL_MAP: dict[str, int] = {"L": 1, "N": 0}


def build_manifest_and_audits(
    raw_dir: Path,
    output_dir: Path,
    report_dir: Path,
    project_root: Path,
    v2_manifest_path: Path | None = None,
    verify_headers: bool = False,
    duplicate_groups_path: Path | None = None,
) -> dict[str, Any]:
    """Scan raw_dir and build manifest_v3, file_audit_v3, and Tasks B/C reports.

    Args:
        raw_dir: Path to raw_v3 FITS directory.
        output_dir: Directory for manifest_v3.parquet, manifest_v3.csv, file_audit_v3.parquet.
        report_dir: Directory for missing_band_analysis.json and cross_version_detailed.json.
        project_root: Repository root for portable relative paths.
        v2_manifest_path: Optional path to manifest_v2.parquet for Task C comparison.
        verify_headers: If True, open every FITS header to verify BAND, RA_OBJ, DEC_OBJ.
        duplicate_groups_path: Optional CSV with ``object_id`` and
            ``leakage_group_id`` columns (near-duplicate groups).  When given,
            ``leakage_group_id`` is replaced by the duplicate-aware grouping.

    Returns:
        Summary dictionary with counts and output paths.
    """
    t0 = time.perf_counter()
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    proj_root_resolved = project_root.resolve()
    objects: dict[str, dict[str, Any]] = {}
    file_rows: list[dict[str, Any]] = []
    duplicate_bands: list[dict[str, str]] = []
    unmatched_files: list[str] = []

    for full_path_str, name, size_bytes in iter_files_scandir(raw_dir):
        if not name.lower().endswith(".fits"):
            continue
        parsed = parse_candidate_filename(name)
        if parsed is None:
            unmatched_files.append(name)
            continue

        object_id = parsed["object_id"]
        pipeline_code = parsed["pipeline"]
        class_code = parsed["class_code"]
        band = parsed["band"]
        if band not in BAND_BIT:
            unmatched_files.append(name)
            continue

        rel_path = os.path.relpath(full_path_str, proj_root_resolved).replace("\\", "/")

        entry = objects.get(object_id)
        if entry is None:
            entry = {
                "object_id": object_id,
                "pipeline_code": pipeline_code,
                "class_code": class_code,
                "target": LABEL_MAP.get(class_code, -1),
                "bands": {},
                "band_mask": 0,
                "ra_obj": np.nan,
                "dec_obj": np.nan,
            }
            objects[object_id] = entry

        if band in entry["bands"]:
            duplicate_bands.append({"object_id": object_id, "band": band, "file": name})
            raise ValueError(f"Duplicate band '{band}' for object {object_id}: {name}")

        if verify_headers:
            with fits.open(full_path_str, memmap=True) as hdul:
                hdr = hdul[0].header
                hdr_band = str(hdr.get("BAND", "")).strip().lower()
                if hdr_band != band:
                    raise ValueError(
                        f"Header BAND '{hdr_band}' != filename band '{band}' in {name}"
                    )
                ra = float(hdr["RA_OBJ"]) if "RA_OBJ" in hdr else np.nan
                dec = float(hdr["DEC_OBJ"]) if "DEC_OBJ" in hdr else np.nan
                if np.isnan(entry["ra_obj"]):
                    entry["ra_obj"] = ra
                    entry["dec_obj"] = dec
                elif (entry["ra_obj"] != ra) or (entry["dec_obj"] != dec):
                    raise ValueError(
                        f"Inconsistent RA_OBJ/DEC_OBJ across bands for {object_id}"
                    )

        entry["bands"][band] = rel_path
        entry["band_mask"] |= BAND_BIT[band]

        file_rows.append(
            {
                "object_id": object_id,
                "pipeline_code": pipeline_code,
                "class_code": class_code,
                "band": band,
                "relative_path": rel_path,
                "size_bytes": size_bytes,
            }
        )

    # Build object-level manifest rows
    manifest_rows: list[dict[str, Any]] = []
    mask_counts: Counter[int] = Counter()
    group_mask_counts: dict[str, Counter[int]] = defaultdict(Counter)
    missing_by_group: dict[str, Counter[str]] = defaultdict(Counter)
    files_by_group_band: Counter[str] = Counter()
    incomplete_objects_list: list[dict[str, Any]] = []

    for object_id in sorted(objects.keys()):
        entry = objects[object_id]
        mask = entry["band_mask"]
        n_bands = mask.bit_count()
        is_complete = mask == FULL_BAND_MASK
        missing = [b for b in EXPECTED_BANDS if not (mask & BAND_BIT[b])]
        group_key = f"{entry['pipeline_code']}_{entry['class_code']}"

        mask_counts[mask] += 1
        group_mask_counts[group_key][mask] += 1
        for b in EXPECTED_BANDS:
            if mask & BAND_BIT[b]:
                files_by_group_band[f"{group_key}_{b}"] += 1
            else:
                missing_by_group[group_key][b] += 1

        if not is_complete:
            incomplete_objects_list.append(
                {"object_id": object_id, "missing_bands": ",".join(missing)}
            )

        manifest_rows.append(
            {
                "object_id": object_id,
                "pipeline_code": entry["pipeline_code"],
                "class_code": entry["class_code"],
                "target": entry["target"],
                "path_g": entry["bands"].get("g"),
                "path_r": entry["bands"].get("r"),
                "path_i": entry["bands"].get("i"),
                "path_z": entry["bands"].get("z"),
                "path_y": entry["bands"].get("y"),
                "n_bands": n_bands,
                "band_mask": mask,
                "missing_bands": ",".join(missing),
                "is_complete_5band": is_complete,
                "leakage_group_id": object_id,
                "ra_obj": entry["ra_obj"],
                "dec_obj": entry["dec_obj"],
                "dataset_version": "raw_v3",
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    leakage_group_source = "object_id"
    if duplicate_groups_path is not None and duplicate_groups_path.exists():
        groups_df = pd.read_csv(duplicate_groups_path)
        manifest_df = attach_leakage_groups(manifest_df, groups_df)
        leakage_group_source = f"duplicate_groups:{duplicate_groups_path}"
    file_audit_df = pd.DataFrame(file_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_parquet = output_dir / "manifest_v3.parquet"
    manifest_csv = output_dir / "manifest_v3.csv"
    file_audit_parquet = output_dir / "file_audit_v3.parquet"

    manifest_df.to_parquet(manifest_parquet, index=False)
    manifest_df.to_csv(manifest_csv, index=False)
    file_audit_df.to_parquet(file_audit_parquet, index=False)

    # Task B: Missing-band analysis
    completeness_by_group: dict[str, dict[str, Any]] = {}
    for gkey, mcounts in sorted(group_mask_counts.items()):
        total_g = sum(mcounts.values())
        comp_g = mcounts.get(FULL_BAND_MASK, 0)
        completeness_by_group[gkey] = {
            "total_objects": total_g,
            "complete_5band": comp_g,
            "incomplete": total_g - comp_g,
            "completeness_rate": round(comp_g / total_g, 6) if total_g else 0.0,
            "missing_bands": dict(sorted(missing_by_group[gkey].items())),
        }

    all_32_masks = {
        f"{m:05b}": {
            "mask_int": m,
            "present_bands": [b for b in EXPECTED_BANDS if m & BAND_BIT[b]],
            "missing_bands": [b for b in EXPECTED_BANDS if not (m & BAND_BIT[b])],
            "object_count": int(mask_counts.get(m, 0)),
        }
        for m in range(32)
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    missing_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_objects": len(manifest_df),
        "complete_5band_objects": int(manifest_df["is_complete_5band"].sum()),
        "incomplete_objects": int((~manifest_df["is_complete_5band"]).sum()),
        "completeness_by_group": completeness_by_group,
        "files_by_group_band": dict(sorted(files_by_group_band.items())),
        "all_32_masks": all_32_masks,
        "incomplete_objects_sample": incomplete_objects_list[:100],
    }
    (report_dir / "missing_band_analysis.json").write_text(
        json.dumps(missing_report, indent=2), encoding="utf-8"
    )

    # Task C: Cross-version investigation
    cross_report: dict[str, Any] = {}
    if v2_manifest_path is not None and v2_manifest_path.exists():
        v2_df = pd.read_parquet(v2_manifest_path)
        v3_lookup = manifest_df.set_index("object_id")

        v2_complete_in_v3: list[str] = []
        v2_incomplete_in_v3: list[dict[str, Any]] = []
        v2_missing_in_v3: list[str] = []
        missing_v2_files: list[dict[str, str]] = []
        exact_sha_matches = 0
        sha_mismatches: list[str] = []

        for _, row in v2_df.iterrows():
            oid = str(row["object_id"])
            if oid not in v3_lookup.index:
                v2_missing_in_v3.append(oid)
                continue
            v3_row = v3_lookup.loc[oid]
            if bool(v3_row["is_complete_5band"]):
                v2_complete_in_v3.append(oid)
            else:
                v2_incomplete_in_v3.append(
                    {"object_id": oid, "missing_bands": str(v3_row["missing_bands"])}
                )

            for b in EXPECTED_BANDS:
                v3_rel = v3_row[f"path_{b}"]
                if pd.isna(v3_rel) or v3_rel is None:
                    missing_v2_files.append(
                        {"object_id": oid, "band": b, "v2_path": str(row[f"path_{b}"])}
                    )
                else:
                    v3_abs = proj_root_resolved / str(v3_rel)
                    sha = compute_sha256(v3_abs)
                    if sha == str(row[f"sha256_{b}"]):
                        exact_sha_matches += 1
                    else:
                        sha_mismatches.append(f"{oid}_{b}")

        cross_report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "v2_total_objects": len(v2_df),
            "v2_complete_in_v3_count": len(v2_complete_in_v3),
            "v2_incomplete_in_v3_count": len(v2_incomplete_in_v3),
            "v2_missing_in_v3_count": len(v2_missing_in_v3),
            "exact_sha256_matches": exact_sha_matches,
            "missing_v2_files_count": len(missing_v2_files),
            "sha_mismatches_count": len(sha_mismatches),
            "v2_incomplete_in_v3_sample": v2_incomplete_in_v3[:50],
            "missing_v2_files_sample": missing_v2_files[:50],
            "sha_mismatches_sample": sha_mismatches[:50],
        }
        (report_dir / "cross_version_detailed.json").write_text(
            json.dumps(cross_report, indent=2), encoding="utf-8"
        )

    elapsed = time.perf_counter() - t0
    return {
        "runtime_seconds": round(elapsed, 2),
        "total_objects": len(manifest_df),
        "total_files": len(file_audit_df),
        "complete_5band_objects": int(manifest_df["is_complete_5band"].sum()),
        "incomplete_objects": int((~manifest_df["is_complete_5band"]).sum()),
        "unmatched_files": len(unmatched_files),
        "manifest_parquet": str(manifest_parquet),
        "manifest_csv": str(manifest_csv),
        "file_audit_parquet": str(file_audit_parquet),
        "leakage_group_source": leakage_group_source,
        "cross_version_summary": cross_report,
    }


def main() -> None:
    """CLI entry point for building manifest_v3 and audit reports."""
    parser = argparse.ArgumentParser(description="Build raw_v3 manifest and audits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/all_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim_v3"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/dataset_audit_v3"))
    parser.add_argument(
        "--v2-manifest", type=Path, default=Path("archive/data/interim_v2/manifest_v2.parquet")
    )
    parser.add_argument(
        "--verify-headers",
        action="store_true",
        help="Open every FITS header to verify BAND, RA_OBJ, DEC_OBJ (slower).",
    )
    parser.add_argument(
        "--duplicate-groups",
        type=Path,
        default=None,
        help="Optional CSV (object_id, leakage_group_id) to make leakage_group_id duplicate-aware.",
    )
    args = parser.parse_args()

    summary = build_manifest_and_audits(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        project_root=Path.cwd(),
        v2_manifest_path=args.v2_manifest,
        verify_headers=args.verify_headers,
        duplicate_groups_path=args.duplicate_groups,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
