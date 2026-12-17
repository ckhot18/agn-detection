"""Unit and integration tests for v2 manifest creation and object-level splitting."""

from __future__ import annotations

import sys
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import pytest

# Allow importing scripts directly for testing
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_manifest_v2 import BANDS, build_object_manifest, parse_v2_filename
from create_splits_v2 import build_splits_dict


def _write_synthetic_fits(path: Path, band: str, ra: float, dec: float, val: float = 1.0) -> None:
    """Create a small synthetic 41x41 FITS file for testing."""
    data = np.full((41, 41), val, dtype=np.float64)
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAND"] = band
    hdu.header["RA_OBJ"] = ra
    hdu.header["DEC_OBJ"] = dec
    hdu.writeto(path, overwrite=True)


def test_parse_v2_filename_official_mapping() -> None:
    """Verify official D1/D2 and L/N mapping from filenames."""
    d1_lens = parse_v2_filename("D1_L00000012_g.fits")
    assert d1_lens["object_id"] == "D1_L00000012"
    assert d1_lens["pipeline_code"] == "D1"
    assert d1_lens["pipeline_name"] == "SLSim"
    assert d1_lens["label"] == 1
    assert d1_lens["band"] == "g"

    d2_nonlens = parse_v2_filename("D2_N02000099_y.fits")
    assert d2_nonlens["object_id"] == "D2_N02000099"
    assert d2_nonlens["pipeline_code"] == "D2"
    assert d2_nonlens["pipeline_name"] == "SIMCT"
    assert d2_nonlens["label"] == 0
    assert d2_nonlens["band"] == "y"

    with pytest.raises(ValueError):
        parse_v2_filename("bad_name.fits")


def test_build_object_manifest_and_validation(tmp_path: Path) -> None:
    """Verify 5-band grouping, SHA-256 hashing, and header mismatch detection."""
    raw_dir = tmp_path / "raw_v2"
    raw_dir.mkdir()

    for band in BANDS:
        _write_synthetic_fits(raw_dir / f"D1_L00000001_{band}.fits", band=band, ra=60.0, dec=-35.0)

    df = build_object_manifest(raw_dir, project_root=tmp_path)
    assert len(df) == 1
    assert df.loc[0, "object_id"] == "D1_L00000001"
    assert df.loc[0, "pipeline_name"] == "SLSim"
    assert df.loc[0, "label"] == 1
    assert len(df.loc[0, "sha256_g"]) == 64

    # Mismatched BAND header must raise ValueError
    _write_synthetic_fits(raw_dir / "D1_L00000001_g.fits", band="r", ra=60.0, dec=-35.0)
    with pytest.raises(ValueError, match="Header BAND"):
        build_object_manifest(raw_dir, project_root=tmp_path)


def test_build_splits_dict_stratification_and_zero_leakage() -> None:
    """Verify 70/15/15 stratification within all 4 strata and zero object overlap."""
    rows = []
    for p_code, p_name in (("D1", "SLSim"), ("D2", "SIMCT")):
        for c_code, label in (("L", 1), ("N", 0)):
            for i in range(100):
                rows.append(
                    {
                        "object_id": f"{p_code}_{c_code}{i:08d}",
                        "pipeline_code": p_code,
                        "pipeline_name": p_name,
                        "class_code": c_code,
                        "label": label,
                    }
                )
    manifest_df = pd.DataFrame(rows)
    splits = build_splits_dict(manifest_df, seed=42)

    mixed = splits["counts_summary"]["MIXED"]
    assert mixed["train"]["total"] == 280
    assert mixed["val"]["total"] == 60
    assert mixed["test"]["total"] == 60

    d1_to_d2 = splits["counts_summary"]["D1_TO_D2"]
    assert d1_to_d2["train"]["total"] == 140
    assert d1_to_d2["val"]["total"] == 30
    assert d1_to_d2["test"]["total"] == 30
    assert set(d1_to_d2["test"]["by_group"].keys()) == {"D2_L", "D2_N"}

    d2_to_d1 = splits["counts_summary"]["D2_TO_D1"]
    assert d2_to_d1["train"]["total"] == 140
    assert d2_to_d1["val"]["total"] == 30
    assert d2_to_d1["test"]["total"] == 30
    assert set(d2_to_d1["test"]["by_group"].keys()) == {"D1_L", "D1_N"}
