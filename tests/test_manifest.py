import pandas as pd
import pytest

from lensed_agn.manifest import load_complete_manifest


def manifest_rows():
    return [{"object_id": "obj", "band": band, "target": 1, "relative_path": f"obj_{band}.fits"} for band in "grizy"]


def write_manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_duplicate_object_band_is_rejected(tmp_path):
    rows = manifest_rows()
    rows.append(rows[0].copy())
    with pytest.raises(ValueError, match="missing or duplicate"):
        load_complete_manifest(write_manifest(tmp_path, rows))


def test_missing_object_band_is_rejected(tmp_path):
    rows = manifest_rows()[:-1]
    with pytest.raises(ValueError, match="missing or duplicate"):
        load_complete_manifest(write_manifest(tmp_path, rows))


def test_contradictory_object_target_is_rejected(tmp_path):
    rows = manifest_rows()
    rows[-1]["target"] = 0
    with pytest.raises(ValueError, match="contradictory"):
        load_complete_manifest(write_manifest(tmp_path, rows))
