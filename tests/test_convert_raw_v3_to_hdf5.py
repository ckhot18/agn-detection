"""Tests for scripts/convert_raw_v3_to_hdf5.py."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
import numpy as np

from scripts.build_manifest_v3 import build_manifest_and_audits
from scripts.convert_raw_v3_to_hdf5 import (
    convert_manifest_to_hdf5,
    validate_hdf5_against_fits,
)


def test_convert_and_validate_hdf5(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for oid in ("D1_L00000001", "D2_N00000002"):
        for b in ("g", "r", "i", "z", "y"):
            arr = np.random.default_rng(1).normal(size=(41, 41)).astype(np.float64)
            hdu = fits.PrimaryHDU(arr)
            hdu.header["BAND"] = b
            hdu.writeto(raw_dir / f"{oid}_{b}.fits", overwrite=True)

    interim_dir = tmp_path / "interim"
    build_manifest_and_audits(
        raw_dir=raw_dir,
        output_dir=interim_dir,
        report_dir=tmp_path / "reports",
        project_root=tmp_path,
        verify_headers=False,
    )

    h5_path = tmp_path / "processed" / "images.h5"
    conv = convert_manifest_to_hdf5(
        manifest_path=interim_dir / "manifest_v3.parquet",
        output_h5_path=h5_path,
        project_root=tmp_path,
        complete_only=True,
    )
    assert conv["objects_written"] == 2
    assert h5_path.exists()

    val = validate_hdf5_against_fits(
        h5_path=h5_path,
        manifest_path=interim_dir / "manifest_v3.parquet",
        project_root=tmp_path,
        sample_size=2,
    )
    assert val["status"] == "PASSED"
    assert val["checked_band_images"] == 10
    assert val["max_abs_diff_f64_vs_f32"] < 1e-5
