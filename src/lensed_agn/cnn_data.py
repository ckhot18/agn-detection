"""PyTorch Dataset and training-only normalization for five-band FITS cutouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .fits_io import BANDS, read_image


def load_object_cube(
    row: Any,
    project_root: Path,
) -> tuple[np.ndarray, int]:
    """Load all five bands (g, r, i, z, y) for one object into a (5, 41, 41) array.

    Non-finite values (NaN, +Inf, -Inf) are explicitly replaced with 0.0 and
    counted. Raises ValueError if any band has an unexpected shape or is
    completely non-finite.

    Args:
        row: Namedtuple/object with path_g..path_y attributes.
        project_root: Repository root for resolving relative FITS paths.

    Returns:
        Tuple of (float32 array of shape (5, 41, 41), count of non-finite pixels).
    """
    planes: list[np.ndarray] = []
    nonfinite_count = 0
    for band in BANDS:
        rel_path = getattr(row, f"path_{band}")
        arr = read_image(project_root / rel_path)
        if arr.shape != (41, 41):
            raise ValueError(f"Expected (41, 41) for {row.object_id} band {band}, got {arr.shape}")
        finite_mask = np.isfinite(arr)
        if not finite_mask.any():
            raise ValueError(f"All pixels are non-finite for {row.object_id} band {band}")
        bad = int((~finite_mask).sum())
        if bad > 0:
            nonfinite_count += bad
            arr = np.where(finite_mask, arr, 0.0)
        planes.append(arr.astype(np.float32, copy=False))
    return np.stack(planes, axis=0), nonfinite_count


def fit_channel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean and std strictly on training images.

    Args:
        images: Array of shape (N, 5, 41, 41) from the training split only.

    Returns:
        Tuple of (mean, std) each with shape (5, 1, 1) float32.
    """
    if images.ndim != 4 or images.shape[1] != len(BANDS):
        raise ValueError(f"Expected (N, 5, H, W), got {images.shape}")
    mean = images.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)[0]
    std = np.maximum(images.std(axis=(0, 2, 3), keepdims=True), 1e-6).astype(np.float32)[0]
    return mean, std


def fit_arcsinh_scale(images: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Compute per-band 3 * MAD scale strictly on training images for arcsinh compression.

    Args:
        images: Array of shape (N, 5, 41, 41) from the training split only.
        eps: Minimum scale floor to prevent division by zero.

    Returns:
        Float32 array of shape (5, 1, 1).
    """
    if images.ndim != 4 or images.shape[1] != len(BANDS):
        raise ValueError(f"Expected (N, 5, H, W), got {images.shape}")
    scales = []
    for b in range(len(BANDS)):
        vals = images[:, b, :, :].ravel()
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        scales.append(max(3.0 * mad, eps))
    return np.array(scales, dtype=np.float32).reshape(len(BANDS), 1, 1)


def apply_dihedral_transform(x: torch.Tensor, k_rot: int, flip_h: bool, flip_v: bool) -> torch.Tensor:
    """Apply identical 90-degree rotation and flips to all 5 bands of a (5, H, W) tensor."""
    out = torch.rot90(x, k=k_rot, dims=(1, 2))
    if flip_h:
        out = torch.flip(out, dims=(2,))
    if flip_v:
        out = torch.flip(out, dims=(1,))
    return out


class FiveBandFitsDataset(Dataset):
    """In-memory PyTorch Dataset for five-band (5, 41, 41) astronomical objects."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        project_root: Path,
        channel_mean: np.ndarray | None = None,
        channel_std: np.ndarray | None = None,
    ) -> None:
        """Load object cubes and apply optional training-fitted normalization.

        Args:
            manifest_df: Object-level manifest subset for one split.
            project_root: Repository root.
            channel_mean: Optional (5, 1, 1) mean array fitted on train split.
            channel_std: Optional (5, 1, 1) std array fitted on train split.
        """
        self.object_ids: list[str] = manifest_df["object_id"].tolist()
        self.labels: np.ndarray = manifest_df["label"].to_numpy(dtype=np.float32)

        cubes: list[np.ndarray] = []
        total_nonfinite = 0
        for row in manifest_df.itertuples(index=False):
            cube, bad = load_object_cube(row, project_root=project_root)
            cubes.append(cube)
            total_nonfinite += bad

        self.images: np.ndarray = np.stack(cubes, axis=0)
        self.nonfinite_pixels_replaced: int = total_nonfinite

        if channel_mean is not None and channel_std is not None:
            self.images = (self.images - channel_mean[None, ...]) / channel_std[None, ...]

    def __len__(self) -> int:
        """Return number of astronomical objects in this split."""
        return len(self.object_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ((5, 41, 41) float32 tensor, scalar float32 label)."""
        x = torch.from_numpy(self.images[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y
