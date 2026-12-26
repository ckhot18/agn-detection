"""Build and validate the v2 object-level master manifest.

This script scans the revised raw dataset directory (read-only), groups the
five optical bands (g, r, i, z, y) into one row per astronomical object,
verifies FITS header consistency (BAND, RA_OBJ, DEC_OBJ), computes SHA-256
checksums for every FITS file, and writes both Parquet and CSV manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from astropy.io import fits
import pandas as pd


BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")
FILENAME_PATTERN = re.compile(
    r"^(?P<pipeline_code>D[12])_(?P<class_code>[LN])(?P<sim_digits>\d+)_(?P<band>[grizy])\.fits$"
)

PIPELINE_MAP: dict[str, str] = {
    "D1": "SLSim",
    "D2": "SIMCT",
}

LABEL_MAP: dict[str, int] = {
    "L": 1,
    "N": 0,
}


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file without modifying it.

    Args:
        file_path: Path to the file to hash.
        chunk_size: Read buffer size in bytes.

    Returns:
        Lowercase hexadecimal SHA-256 digest string.
    """
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_v2_filename(filename: str) -> dict[str, Any]:
    """Parse a v2 FITS filename into object metadata using the official convention.

    Official challenge mapping:
        D1 -> SLSim, D2 -> SIMCT, L -> 1 (lens), N -> 0 (non-lens).

    Args:
        filename: Base filename (e.g., 'D1_L00000000_g.fits').

    Returns:
        Dictionary with object_id, pipeline_code, pipeline_name, class_code,
        label, and band.

    Raises:
        ValueError: If the filename does not match the expected v2 pattern.
    """
    match = FILENAME_PATTERN.match(filename)
    if not match:
        raise ValueError(f"Filename does not match expected v2 pattern: {filename}")

    pipeline_code = match.group("pipeline_code")
    class_code = match.group("class_code")
    sim_digits = match.group("sim_digits")
    band = match.group("band")

    return {
        "object_id": f"{pipeline_code}_{class_code}{sim_digits}",
        "pipeline_code": pipeline_code,
        "pipeline_name": PIPELINE_MAP[pipeline_code],
        "class_code": class_code,
        "label": LABEL_MAP[class_code],
        "band": band,
    }


def read_fits_header_metadata(file_path: Path) -> dict[str, Any]:
    """Read BAND, RA_OBJ, and DEC_OBJ from the primary HDU of a FITS file.

    Args:
        file_path: Path to the FITS file.

    Returns:
        Dictionary containing 'band', 'ra_obj', and 'dec_obj'.

    Raises:
        ValueError: If required header keywords are missing.
    """
    with fits.open(file_path, memmap=False) as hdul:
        header = hdul[0].header
        for key in ("BAND", "RA_OBJ", "DEC_OBJ"):
            if key not in header:
                raise ValueError(f"Missing FITS header keyword '{key}' in {file_path}")
        return {
            "band": str(header["BAND"]).strip(),
            "ra_obj": float(header["RA_OBJ"]),
            "dec_obj": float(header["DEC_OBJ"]),
        }


def build_object_manifest(raw_dir: Path, project_root: Path) -> pd.DataFrame:
    """Scan raw_dir and construct a validated one-row-per-object manifest.

    Args:
        raw_dir: Directory containing the FITS files (searched recursively).
        project_root: Repository root used to store portable relative paths.

    Returns:
        A DataFrame with one row per astronomical object, sorted by object_id.

    Raises:
        FileNotFoundError: If raw_dir does not exist or contains no FITS files.
        ValueError: If any object has missing/duplicate bands, mismatched BAND
            headers, or inconsistent RA_OBJ/DEC_OBJ across its five bands.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    fits_paths = sorted(raw_dir.rglob("*.fits"))
    if not fits_paths:
        raise FileNotFoundError(f"No .fits files found under {raw_dir}")

    grouped: dict[str, dict[str, Any]] = defaultdict(dict)

    for path in fits_paths:
        if not path.exists():
            raise FileNotFoundError(f"Referenced FITS file does not exist: {path}")

        parsed = parse_v2_filename(path.name)
        object_id = parsed["object_id"]
        band = parsed["band"]

        if band in grouped[object_id].get("bands", {}):
            raise ValueError(f"Duplicate band '{band}' for object {object_id}")

        header_meta = read_fits_header_metadata(path)
        if header_meta["band"] != band:
            raise ValueError(
                f"Header BAND '{header_meta['band']}' != filename band '{band}' in {path.name}"
            )

        rel_path = path.resolve().relative_to(project_root.resolve()).as_posix()
        sha256 = compute_sha256(path)

        entry = grouped[object_id]
        if "meta" not in entry:
            entry["meta"] = {
                "object_id": object_id,
                "pipeline_code": parsed["pipeline_code"],
                "pipeline_name": parsed["pipeline_name"],
                "class_code": parsed["class_code"],
                "label": parsed["label"],
                "ra_obj": header_meta["ra_obj"],
                "dec_obj": header_meta["dec_obj"],
            }
            entry["bands"] = {}
        else:
            # Verify all 5 bands of the same object share identical RA_OBJ and DEC_OBJ
            if (
                entry["meta"]["ra_obj"] != header_meta["ra_obj"]
                or entry["meta"]["dec_obj"] != header_meta["dec_obj"]
            ):
                raise ValueError(
                    f"Inconsistent RA_OBJ/DEC_OBJ across bands for object {object_id}"
                )

        entry["bands"][band] = {"path": rel_path, "sha256": sha256}

    rows: list[dict[str, Any]] = []
    for object_id in sorted(grouped.keys()):
        entry = grouped[object_id]
        bands_dict = entry["bands"]
        if set(bands_dict.keys()) != set(BANDS):
            missing = sorted(set(BANDS) - set(bands_dict.keys()))
            raise ValueError(f"Object {object_id} is missing bands: {missing}")

        row = dict(entry["meta"])
        for band in BANDS:
            row[f"path_{band}"] = bands_dict[band]["path"]
        for band in BANDS:
            row[f"sha256_{band}"] = bands_dict[band]["sha256"]
        rows.append(row)

    df = pd.DataFrame(rows)
    validate_manifest_df(df, project_root=project_root)
    return df


def validate_manifest_df(df: pd.DataFrame, project_root: Path) -> None:
    """Run strict validation checks on an object-level manifest DataFrame.

    Args:
        df: Object-level manifest DataFrame.
        project_root: Repository root for checking that all relative paths exist.

    Raises:
        ValueError: If schema, uniqueness, label, or path checks fail.
    """
    required_cols = [
        "object_id",
        "pipeline_code",
        "pipeline_name",
        "class_code",
        "label",
        "ra_obj",
        "dec_obj",
        *(f"path_{b}" for b in BANDS),
        *(f"sha256_{b}" for b in BANDS),
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required columns: {missing_cols}")

    if df["object_id"].isna().any() or df["object_id"].duplicated().any():
        raise ValueError("object_id must be non-null and unique (one row per object)")

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected label values: {sorted(df['label'].unique())}")

    for band in BANDS:
        col = f"path_{band}"
        if df[col].isna().any():
            raise ValueError(f"Null paths found in {col}")
        for rel_path in df[col]:
            if not (project_root / rel_path).exists():
                raise ValueError(f"Referenced path does not exist: {rel_path}")


def main() -> None:
    """CLI entry point to build and save manifest_v2.parquet and manifest_v2.csv."""
    parser = argparse.ArgumentParser(description="Build v2 object-level manifest.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw_v2/small_dataset"),
        help="Path to raw_v2 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim_v2"),
        help="Output directory for manifest_v2.parquet and manifest_v2.csv.",
    )
    args = parser.parse_args()

    project_root = Path.cwd()
    manifest_df = build_object_manifest(args.raw_dir, project_root=project_root)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.output_dir / "manifest_v2.parquet"
    csv_path = args.output_dir / "manifest_v2.csv"

    manifest_df.to_parquet(parquet_path, index=False)
    manifest_df.to_csv(csv_path, index=False)

    print(f"Saved {len(manifest_df)} object rows to {parquet_path} and {csv_path}")
    print("Counts by pipeline_code and class_code:")
    print(manifest_df.groupby(["pipeline_code", "pipeline_name", "class_code", "label"]).size())


if __name__ == "__main__":
    main()
