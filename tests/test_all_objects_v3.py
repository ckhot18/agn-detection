"""Tests for extending raw_v3 splits and masked extraction to all objects."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd

from scripts.create_splits_all_v3 import build_all_objects_splits
from scripts.create_splits_v3 import build_splits_v3_dict
from scripts.extract_lens_features_incomplete_v3 import extract_incomplete_features


def _synthetic_manifest() -> pd.DataFrame:
    rows = []
    for pipeline in ("D1", "D2"):
        for class_code in ("L", "N"):
            prefix = f"{pipeline}_{class_code}"
            for j in range(20):
                rows.append(
                    {
                        "object_id": f"{prefix}_C{j:02d}",
                        "pipeline_code": pipeline,
                        "class_code": class_code,
                        "target": int(class_code == "L"),
                        "is_complete_5band": True,
                        "n_bands": 5,
                        "band_mask": 31,
                    }
                )
            for j in range(10):
                rows.append(
                    {
                        "object_id": f"{prefix}_I{j:02d}",
                        "pipeline_code": pipeline,
                        "class_code": class_code,
                        "target": int(class_code == "L"),
                        "is_complete_5band": False,
                        "n_bands": 4,
                        "band_mask": 31 - (1 << (j % 5)),
                    }
                )
    return pd.DataFrame(rows)


def test_build_all_objects_splits_covers_every_object_without_overlap() -> None:
    manifest = _synthetic_manifest()
    base = build_splits_v3_dict(manifest, seed=42)
    extended = build_all_objects_splits(manifest, base, seed=42)

    assert extended["total_manifest_objects"] == len(manifest) == 120
    assert extended["complete_5band_objects"] == 80
    assert extended["incomplete_band_objects"] == 40
    all_ids = set(manifest["object_id"])
    for setting_name in ("ALL_MIXED", "ALL_D1_TO_D2", "ALL_D2_TO_D1"):
        parts = extended["settings"][setting_name]
        train, val, test = set(parts["train"]), set(parts["val"]), set(parts["test"])
        assert not (train & val) and not (train & test) and not (val & test)
        assert (train | val | test) <= all_ids
    mixed = extended["settings"]["ALL_MIXED"]
    assert set(mixed["train"]) | set(mixed["val"]) | set(mixed["test"]) == all_ids
    mixed_counts = extended["counts_summary"]["ALL_MIXED"]
    assert sum(mixed_counts[part]["total"] for part in ("train", "val", "test")) == 120
    assert sum(mixed_counts[part]["incomplete"] for part in ("train", "val", "test")) == 40
    # Complete object assignments must be identical to the original splits.
    for part in ("train", "val", "test"):
        complete_in_mixed = {oid for oid in mixed[part] if "_C" in oid}
        assert complete_in_mixed == set(base["settings"]["MIXED"][part])
    assert extended == build_all_objects_splits(manifest, base, seed=42)


def _write_fits(path: Path, value: float) -> None:
    image = np.full((41, 41), value, dtype=">f8")
    image[20, 20] = value + 10.0
    fits.PrimaryHDU(image).writeto(path)


def test_extract_incomplete_features_writes_nan_masked_table(tmp_path: Path) -> None:
    rows = []
    for i in range(4):
        object_id = f"D1_L_I{i}"
        is_complete = i == 1
        missing_band = None if is_complete else ("grizy"[i])
        band_paths = {}
        band_mask = 0
        n_bands = 0
        for bi, band in enumerate("grizy"):
            if band == missing_band:
                band_paths[f"path_{band}"] = np.nan
                continue
            fpath = tmp_path / f"{object_id}_{band}.fits"
            _write_fits(fpath, float(bi + 1 + i))
            band_paths[f"path_{band}"] = str(fpath)
            band_mask |= 1 << bi
            n_bands += 1
        rows.append(
            {
                "object_id": object_id,
                "pipeline_code": "D1",
                "class_code": "L",
                "target": 1,
                "is_complete_5band": is_complete,
                "n_bands": n_bands,
                "band_mask": band_mask,
                **band_paths,
            }
        )
    manifest_df = pd.DataFrame(rows)
    manifest_path = tmp_path / "manifest.parquet"
    manifest_df.to_parquet(manifest_path, index=False)
    output_path = tmp_path / "features.parquet"
    df, info = extract_incomplete_features(manifest_path, output_path, batch_size=2)

    # i=1 is complete and must be skipped -> 3 incomplete rows.
    assert len(df) == 3
    assert output_path.is_file()
    assert info["n_objects"] == 3
    assert info["astropy_fallback_files"] == 0
    assert df["object_id"].tolist() == ["D1_L_I0", "D1_L_I2", "D1_L_I3"]
    # Row I0 is missing g (index 0); I2 missing i (index 2); I3 missing z (index 3).
    row0 = df.iloc[0]
    assert np.isnan(row0["g_background"])
    assert np.isnan(row0["color_ratio_g_r"])
    assert np.isfinite(row0["r_background"])
    assert np.isfinite(row0["color_ratio_r_i"])
    row2 = df.iloc[1]
    assert np.isnan(row2["color_ratio_r_i"]) and np.isnan(row2["color_ratio_i_z"])
    assert np.isfinite(row2["color_ratio_g_r"]) and np.isfinite(row2["color_ratio_z_y"])
    # All rows have >=2 bands and a single central peak; features are finite or
    # NaN only where required bands are unavailable.
    feature_matrix = df.iloc[:, 6:].to_numpy(dtype=np.float64)
    assert not np.isinf(feature_matrix).any()
    assert info["determinism_max_abs_diff"] <= 1e-4
