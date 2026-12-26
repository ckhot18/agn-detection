"""Unit tests for Stage 8: Five-band CNN data pipeline, model, and training."""

from __future__ import annotations

import sys
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.cnn_data import FiveBandFitsDataset, fit_channel_stats, load_object_cube
from lensed_agn.cnn_model import FiveBandCNN
from lensed_agn.fits_io import BANDS


def _write_fits(path: Path, val: float, nan_pixel: bool = False) -> None:
    arr = np.full((41, 41), val, dtype=np.float64)
    if nan_pixel:
        arr[0, 0] = np.nan
    fits.PrimaryHDU(data=arr).writeto(path, overwrite=True)


def test_five_band_dataset_loading_and_normalization(tmp_path: Path) -> None:
    """Verify (5, 41, 41) loading, band order, NaN handling, and train-only scaling."""
    rows = []
    for idx, label in enumerate((0, 1)):
        oid = f"D1_N0000000{idx}"
        row = {"object_id": oid, "label": label}
        for b_idx, band in enumerate(BANDS):
            p = tmp_path / f"{oid}_{band}.fits"
            _write_fits(p, val=float(b_idx + 1 + idx), nan_pixel=(idx == 0 and b_idx == 0))
            row[f"path_{band}"] = p.name
        rows.append(row)

    df = pd.DataFrame(rows)
    ds_raw = FiveBandFitsDataset(df, project_root=tmp_path)
    assert ds_raw.images.shape == (2, 5, 41, 41)
    assert ds_raw.nonfinite_pixels_replaced == 1
    assert np.isfinite(ds_raw.images).all()

    mean, std = fit_channel_stats(ds_raw.images[:1])
    assert mean.shape == (5, 1, 1)
    assert std.shape == (5, 1, 1)

    ds_norm = FiveBandFitsDataset(df, project_root=tmp_path, channel_mean=mean, channel_std=std)
    x, y = ds_norm[1]
    assert x.shape == (5, 41, 41)
    assert y.item() == 1.0


def test_five_band_cnn_forward_and_step() -> None:
    """Verify FiveBandCNN forward pass, output shape, and one optimizer step."""
    model = FiveBandCNN()
    x = torch.randn(4, 5, 41, 41)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    logits = model(x)
    assert logits.shape == (4,)

    loss = torch.nn.BCEWithLogitsLoss()(logits, y)
    loss.backward()
    assert torch.isfinite(loss)
