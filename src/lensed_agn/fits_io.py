"""Small, explicit FITS readers for one five-band astronomical object."""
from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
from astropy.io import fits

BANDS: Final[tuple[str, ...]] = ("g", "r", "i", "z", "y")


def read_image(path: str | Path) -> np.ndarray:
    """Read the first numeric 2-D FITS image as finite float32 values.

    FITS files in this project currently have a primary 41x41 image.  The
    search makes this resilient to a later file with an empty primary HDU.
    """
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue
            image = np.asarray(hdu.data)
            if image.ndim == 2 and np.issubdtype(image.dtype, np.number):
                result = image.astype(np.float32, copy=True)
                result[~np.isfinite(result)] = np.nan
                return result
    raise ValueError(f"No numeric 2-D image HDU in {path}")


def _parse_primary_header(data: bytes) -> tuple[dict[str, str], int]:
    """Parse FITS header cards from raw file bytes and return (header, data offset)."""
    offset = 0
    header: dict[str, str] = {}
    while offset + 2880 <= len(data):
        block = data[offset : offset + 2880]
        done = False
        for start in range(0, 2880, 80):
            raw_card = block[start : start + 80]
            card = raw_card.decode("ascii", errors="ignore")
            keyword = card[:8].strip()
            if keyword == "END":
                done = True
                break
            if card[8:10] == "= ":
                header[keyword] = card[10:].split("/")[0].strip()
        offset += 2880
        if done:
            break
    if not header:
        raise ValueError("Empty or unreadable FITS header")
    return header, offset


def read_image_fast(path: str | Path) -> np.ndarray:
    """Fast reader for the audited simple two-dimensional FITS cutouts.

    The raw_v3 audit verified that every file contains one Primary HDU with a
    ``BITPIX=-64`` big-endian 2-D image.  This function parses that structure
    directly to avoid repeated astropy object setup across hundreds of
    thousands of small files.  It validates SIMPLE, NAXIS, BITPIX, NAXIS1, and
    NAXIS2 and raises ``ValueError`` for anything outside that audited format;
    callers may fall back to :func:`read_image` for non-standard files.

    Args:
        path: Path to a single-band FITS file.

    Returns:
        Float32 2-D array with non-finite pixels mapped to ``NaN``.
    """
    data = Path(path).read_bytes()
    header, data_offset = _parse_primary_header(data)
    if header.get("SIMPLE") != "T":
        raise ValueError(f"Not a simple FITS file: {path}")
    if int(header.get("NAXIS", "0")) != 2:
        raise ValueError(f"Expected 2-D image in {path}")
    if int(header.get("BITPIX", "0")) != -64:
        raise ValueError(f"Expected BITPIX=-64 double image in {path}")
    naxis1 = int(header["NAXIS1"])
    naxis2 = int(header["NAXIS2"])
    n_pixels = naxis1 * naxis2
    expected_bytes = data_offset + n_pixels * 8
    if len(data) < expected_bytes:
        raise ValueError(f"Truncated FITS data in {path}")
    image = np.frombuffer(data, dtype=">f8", count=n_pixels, offset=data_offset).reshape(
        naxis2, naxis1
    )
    result = image.astype(np.float32, copy=True)
    result[~np.isfinite(result)] = np.nan
    return result


def object_band_paths(rows, root: str | Path) -> dict[str, Path]:
    """Resolve manifest rows for one object, requiring each expected band once."""
    root = Path(root)
    paths: dict[str, Path] = {}
    for row in rows.itertuples(index=False):
        band = str(row.band).lower()
        if band not in BANDS or band in paths:
            raise ValueError(f"Missing or duplicated band while reading object: {band}")
        value = getattr(row, "relative_path", getattr(row, "file_path", None))
        if value is None:
            raise ValueError("Manifest needs relative_path or file_path")
        paths[band] = root / value if hasattr(row, "relative_path") else Path(value)
    missing = set(BANDS) - paths.keys()
    if missing:
        raise ValueError(f"Object is missing bands: {sorted(missing)}")
    return paths
