"""Tests for the fast validated raw_v3 FITS reader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from lensed_agn.fits_io import read_image, read_image_fast


def test_read_image_fast_matches_astropy_reader(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    primary = fits.PrimaryHDU(rng.normal(0.5, 0.1, size=(41, 41)).astype(">f8"))
    primary.header["RA_OBJ"] = 12.3
    path = tmp_path / "img.fits"
    primary.writeto(path)

    fast = read_image_fast(path)
    slow = read_image(path)
    assert fast.shape == (41, 41)
    assert fast.dtype == np.float32
    np.testing.assert_array_equal(fast, slow)


def test_read_image_fast_rejects_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "unsupported.fits"
    fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32)).writeto(path)
    with pytest.raises(ValueError, match="BITPIX=-64"):
        read_image_fast(path)
