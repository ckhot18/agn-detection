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
