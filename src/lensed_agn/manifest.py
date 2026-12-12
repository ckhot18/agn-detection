"""Manifest loading and object-level validation."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .fits_io import BANDS


def load_complete_manifest(path: str | Path) -> pd.DataFrame:
    manifest = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, dtype={"sim_id": str})
    needed = {"object_id", "band", "target", "relative_path"}
    missing = needed - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest.groupby("object_id").target.nunique().gt(1).any():
        raise ValueError("An object has contradictory targets")
    counts = manifest.groupby(["object_id", "band"]).size().unstack(fill_value=0).reindex(columns=BANDS, fill_value=0)
    invalid = counts.index[~counts.eq(1).all(axis=1)]
    if len(invalid):
        raise ValueError(f"Manifest has {len(invalid)} objects with missing or duplicate bands")
    complete = manifest.copy()
    return complete
