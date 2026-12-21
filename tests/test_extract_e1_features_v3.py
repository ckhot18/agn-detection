"""Tests for scripts/extract_e1_features_v3.py."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
import numpy as np

from scripts.build_manifest_v3 import build_manifest_and_audits
from scripts.convert_raw_v3_to_hdf5 import convert_manifest_to_hdf5
from scripts.extract_e1_features_v3 import check_determinism, extract_v3_feature_table


def test_extract_e1_features_v3_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rng = np.random.default_rng(7)
    for oid in ("D1_L00000001", "D2_N00000002"):
        for b in ("g", "r", "i", "z", "y"):
            hdu = fits.PrimaryHDU(rng.normal(size=(41, 41)).astype(np.float64))
            hdu.header["BAND"] = b
            hdu.writeto(raw_dir / f"{oid}_{b}.fits", overwrite=True)

    interim = tmp_path / "interim"
    build_manifest_and_audits(
        raw_dir=raw_dir,
        output_dir=interim,
        report_dir=tmp_path / "reports",
        project_root=tmp_path,
        verify_headers=False,
    )
    h5_path = tmp_path / "processed" / "images_v3.h5"
    convert_manifest_to_hdf5(
        manifest_path=interim / "manifest_v3.parquet",
        output_h5_path=h5_path,
        project_root=tmp_path,
        complete_only=True,
    )

    df = extract_v3_feature_table(interim / "manifest_v3.parquet", h5_path, batch_size=1)
    assert len(df) == 2
    assert df.shape == (2, 60)
    assert check_determinism(h5_path, df, n_check=2) is True
