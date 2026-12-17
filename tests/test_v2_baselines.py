"""Unit tests for Stage A-C v2 feature extraction and baseline evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from extract_e1_features_v2 import METADATA_COLUMNS, extract_v2_feature_table
from lensed_agn.fits_io import BANDS
from lensed_agn.schema import E1_FEATURE_NAMES
from train_baselines_v2 import (
    compute_threshold_metrics,
    make_model,
    select_val_f1_threshold,
    stratified_bootstrap_ci,
)


def _write_gaussian_fits(path: Path, band: str, amp: float, seed: int) -> None:
    """Write a synthetic 41x41 FITS image with noise + central Gaussian."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((41, 41))
    img = rng.normal(0.0, 0.1, size=(41, 41)) + amp * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / 6.0)
    hdu = fits.PrimaryHDU(data=img.astype(np.float64))
    hdu.header["BAND"] = band
    hdu.header["RA_OBJ"] = 60.0
    hdu.header["DEC_OBJ"] = -35.0
    hdu.writeto(path, overwrite=True)


def test_extract_v2_feature_table_schema_and_determinism(tmp_path: Path) -> None:
    """Verify 56-feature extraction, metadata separation, and determinism."""
    rows = []
    for idx, (p_code, p_name, c_code, label, amp) in enumerate(
        [("D1", "SLSim", "L", 1, 5.0), ("D2", "SIMCT", "N", 0, 1.0)]
    ):
        oid = f"{p_code}_{c_code}0000000{idx}"
        row = {
            "object_id": oid,
            "pipeline_code": p_code,
            "pipeline_name": p_name,
            "class_code": c_code,
            "label": label,
            "ra_obj": 60.0 + idx,
            "dec_obj": -35.0,
        }
        for b_idx, band in enumerate(BANDS):
            f_path = tmp_path / f"{oid}_{band}.fits"
            _write_gaussian_fits(f_path, band=band, amp=amp, seed=100 * idx + b_idx)
            row[f"path_{band}"] = f_path.name
        rows.append(row)

    manifest_df = pd.DataFrame(rows)
    feats_a = extract_v2_feature_table(manifest_df, project_root=tmp_path)
    feats_b = extract_v2_feature_table(manifest_df, project_root=tmp_path)

    assert list(feats_a.columns) == [*E1_FEATURE_NAMES, *METADATA_COLUMNS]
    assert len(E1_FEATURE_NAMES) == 56
    assert np.array_equal(
        feats_a.loc[:, list(E1_FEATURE_NAMES)].to_numpy(),
        feats_b.loc[:, list(E1_FEATURE_NAMES)].to_numpy(),
    )


def test_make_model_configs_and_threshold_helpers() -> None:
    """Verify baseline model defaults, threshold selection, and stratified bootstrap."""
    dummy, d_cfg = make_model("dummy")
    assert d_cfg["strategy"] == "most_frequent"
    assert dummy.strategy == "most_frequent"

    logreg, lr_cfg = make_model("logreg")
    assert lr_cfg["class_weight"] is None
    assert logreg.named_steps["clf"].class_weight is None

    et, et_cfg = make_model("extra_trees")
    assert et_cfg["class_weight"] is None
    assert et.class_weight is None

    y_val = np.array([0, 0, 0, 1, 1, 1])
    p_val = np.array([0.1, 0.2, 0.35, 0.4, 0.8, 0.9])
    thresh = select_val_f1_threshold(y_val, p_val)
    assert 0.35 <= thresh <= 0.45

    m = compute_threshold_metrics(y_val, p_val, threshold=thresh)
    assert m["f1"] == pytest.approx(1.0)
    assert m["balanced_accuracy"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[3, 0], [0, 3]]

    strata = np.array(["D1_N", "D1_N", "D2_N", "D1_L", "D1_L", "D2_L"])
    ci = stratified_bootstrap_ci(y_val, p_val, strata=strata, n_boot=50, seed=42)
    assert 0.0 <= ci["roc_auc"]["ci95_low"] <= ci["roc_auc"]["ci95_high"] <= 1.0
    assert 0.0 <= ci["average_precision"]["ci95_low"] <= ci["average_precision"]["ci95_high"] <= 1.0
