"""Tests for scripts/build_manifest_v3.py."""

from __future__ import annotations

import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import pytest

from scripts.build_manifest_v3 import build_manifest_and_audits


def _write_fits(path: Path, band: str, ra: float = 10.0, dec: float = -5.0) -> None:
    hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float64))
    hdu.header["BAND"] = band
    hdu.header["RA_OBJ"] = ra
    hdu.header["DEC_OBJ"] = dec
    hdu.writeto(path, overwrite=True)


def test_build_manifest_handles_complete_missing_and_v2_overlap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "interim_v3"
    rep_dir = tmp_path / "reports"

    # Complete object D1_L00000001
    for b in ("g", "r", "i", "z", "y"):
        _write_fits(raw_dir / f"D1_L00000001_{b}.fits", band=b, ra=1.0, dec=2.0)

    # Incomplete object D2_N00000002 (missing r, z)
    for b in ("g", "i", "y"):
        _write_fits(raw_dir / f"D2_N00000002_{b}.fits", band=b, ra=3.0, dec=4.0)

    # Fake v2 manifest with D1_L00000001 (complete) and D2_N00000002 (incomplete in v3)
    v2_manifest = tmp_path / "manifest_v2.parquet"
    from scripts.inspect_raw_v3 import compute_sha256

    v2_rows = []
    for oid, ra, dec in [("D1_L00000001", 1.0, 2.0), ("D2_N00000002", 3.0, 4.0)]:
        row = {"object_id": oid, "ra_obj": ra, "dec_obj": dec}
        for b in ("g", "r", "i", "z", "y"):
            p = raw_dir / f"{oid}_{b}.fits"
            row[f"path_{b}"] = str(p)
            row[f"sha256_{b}"] = compute_sha256(p) if p.exists() else "0" * 64
        v2_rows.append(row)
    pd.DataFrame(v2_rows).to_parquet(v2_manifest, index=False)

    summary = build_manifest_and_audits(
        raw_dir=raw_dir,
        output_dir=out_dir,
        report_dir=rep_dir,
        project_root=tmp_path,
        v2_manifest_path=v2_manifest,
        verify_headers=True,
    )

    assert summary["total_objects"] == 2
    assert summary["complete_5band_objects"] == 1
    assert summary["incomplete_objects"] == 1

    df = pd.read_parquet(out_dir / "manifest_v3.parquet")
    assert df["object_id"].is_unique
    assert len(df) == 2

    row_inc = df[df["object_id"] == "D2_N00000002"].iloc[0]
    assert bool(row_inc["is_complete_5band"]) is False
    assert row_inc["n_bands"] == 3
    assert row_inc["missing_bands"] == "r,z"
    assert pd.isna(row_inc["path_r"])
    assert pd.isna(row_inc["path_z"])

    cross = json.loads((rep_dir / "cross_version_detailed.json").read_text(encoding="utf-8"))
    assert cross["v2_complete_in_v3_count"] == 1
    assert cross["v2_incomplete_in_v3_count"] == 1
    assert cross["missing_v2_files_count"] == 2


def test_build_manifest_detects_band_mismatch_and_coord_inconsistency(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_fits(raw_dir / "D1_L00000001_g.fits", band="r", ra=1.0, dec=2.0)

    with pytest.raises(ValueError, match="Header BAND"):
        build_manifest_and_audits(
            raw_dir=raw_dir,
            output_dir=tmp_path / "out",
            report_dir=tmp_path / "rep",
            project_root=tmp_path,
            verify_headers=True,
        )

    # Fix band, break RA_OBJ consistency
    _write_fits(raw_dir / "D1_L00000001_g.fits", band="g", ra=1.0, dec=2.0)
    _write_fits(raw_dir / "D1_L00000001_r.fits", band="r", ra=99.0, dec=2.0)

    with pytest.raises(ValueError, match="Inconsistent RA_OBJ/DEC_OBJ"):
        build_manifest_and_audits(
            raw_dir=raw_dir,
            output_dir=tmp_path / "out",
            report_dir=tmp_path / "rep",
            project_root=tmp_path,
            verify_headers=True,
        )
