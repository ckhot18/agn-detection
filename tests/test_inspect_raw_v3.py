"""Tests for filename parsing and 5-band grouping in scripts/inspect_raw_v3.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.inspect_raw_v3 import (
    derive_filename_pattern,
    parse_candidate_filename,
    run_inventory,
)


def test_parse_candidate_filename_standard() -> None:
    parsed = parse_candidate_filename("D1_L00000000_g.fits")
    assert parsed is not None
    assert parsed["pipeline"] == "D1"
    assert parsed["class_code"] == "L"
    assert parsed["sim_id"] == "00000000"
    assert parsed["object_id"] == "D1_L00000000"
    assert parsed["band"] == "g"
    assert parsed["parser_used"] == "candidate"


def test_parse_candidate_filename_generic_fallback() -> None:
    parsed = parse_candidate_filename("SLSim_N123_y.fits")
    assert parsed is not None
    assert parsed["pipeline"] == "SLSim"
    assert parsed["class_code"] == "N"
    assert parsed["object_id"] == "SLSim_N123"
    assert parsed["band"] == "y"


def test_parse_candidate_filename_unmatched() -> None:
    assert parse_candidate_filename("README.txt") is None
    assert parse_candidate_filename("single.fits") is None


def test_derive_filename_pattern() -> None:
    assert derive_filename_pattern("D1_L00000000_g.fits") == "D<DIGITS>_L<DIGITS>_<BAND>.fits"


def test_run_inventory_detects_complete_missing_and_duplicate_bands(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "out"

    # Complete 5-band object
    for b in ("g", "r", "i", "z", "y"):
        (raw_dir / f"D1_L00000001_{b}.fits").write_bytes(b"x" * 10)

    # Incomplete 4-band object (missing r)
    for b in ("g", "i", "z", "y"):
        (raw_dir / f"D2_N00000002_{b}.fits").write_bytes(b"x" * 10)

    # Non-FITS file
    (raw_dir / "notes.txt").write_text("hello", encoding="utf-8")

    report = run_inventory(raw_dir, out_dir)
    assert report["total_files"] == 10
    assert report["extension_counts"][".fits"] == 9
    assert report["extension_counts"][".txt"] == 1
    assert report["total_objects"] == 2
    assert report["complete_5band_objects"] == 1
    assert report["incomplete_objects"] == 1
    assert report["missing_band_counts"] == {"r": 1}
    assert (out_dir / "inventory.json").exists()
    loaded = json.loads((out_dir / "inventory.json").read_text(encoding="utf-8"))
    assert loaded["total_objects"] == 2
