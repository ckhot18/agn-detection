"""Small self-supervised pretraining utilities for masked-band cutouts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def stratified_train_subset(
    meta_df: pd.DataFrame,
    max_objects: int,
    seed: int = 42,
    min_per_stratum: int = 1,
) -> np.ndarray:
    """Return deterministic stratified object IDs from a split metadata table.

    Strata are ``pipeline_code_class_code``.  Every stratum contributes up to
    its fair share of ``max_objects``; remaining capacity is distributed
    proportionally to stratum size.  ID order follows the input table.
    """
    if max_objects <= 0:
        raise ValueError("max_objects must be positive")
    if len(meta_df) == 0:
        return np.array([], dtype=str)
    required = {"object_id", "pipeline_code", "class_code"}
    missing = required - set(meta_df.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")
    if meta_df["object_id"].astype(str).duplicated().any():
        raise ValueError("Duplicate object_id in metadata")
    if max_objects >= len(meta_df):
        return meta_df["object_id"].astype(str).to_numpy()

    rng = np.random.default_rng(seed)
    strata = (
        meta_df["pipeline_code"].astype(str)
        + "_"
        + meta_df["class_code"].astype(str)
    ).to_numpy()
    groups = sorted(pd.unique(strata))
    if max_objects < len(groups) * min_per_stratum:
        raise ValueError(
            "max_objects is too small to satisfy min_per_stratum for every stratum"
        )
    counts = {g: int((strata == g).sum()) for g in groups}
    total = sum(counts.values())
    quotas: dict[str, int] = {}
    for g in groups:
        quotas[g] = min(counts[g], max(min_per_stratum, int(max_objects * counts[g] / total)))
    # Trim from the largest quota down if rounding exceeded the budget.
    while sum(quotas.values()) > max_objects:
        g = max(groups, key=lambda name: (quotas[name], counts[name], name))
        if quotas[g] <= min_per_stratum:
            break
        quotas[g] -= 1
    # Add remaining slots to strata with unused objects, largest remainder first.
    remainders = {
        g: (max_objects * counts[g] / total) - (max_objects * counts[g] // total)
        for g in groups
    }
    while sum(quotas.values()) < max_objects:
        candidates = [g for g in groups if quotas[g] < counts[g]]
        if not candidates:
            break
        g = max(candidates, key=lambda name: (remainders[name], counts[name], name))
        quotas[g] += 1
        remainders[g] = -1.0

    selected: set[str] = set()
    for g in groups:
        idx = np.flatnonzero(strata == g)
        take = int(quotas[g])
        if take >= len(idx):
            chosen = idx
        else:
            chosen = rng.choice(idx, size=take, replace=False)
        selected.update(meta_df.iloc[np.sort(chosen)]["object_id"].astype(str))
    mask = meta_df["object_id"].astype(str).isin(selected).to_numpy()
    return meta_df.loc[mask, "object_id"].astype(str).to_numpy()


def random_dihedral(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply an independent random dihedral transform to each image in a batch.

    Args:
        x: Tensor ``(B, C, H, W)``.
        generator: Torch generator for reproducible draws.
    """
    if x.ndim != 4:
        raise ValueError("random_dihedral expects a 4-D (B, C, H, W) tensor")
    out = x.clone()
    for i in range(out.shape[0]):
        k = int(torch.randint(0, 4, (1,), generator=generator).item())
        if k:
            out[i] = torch.rot90(out[i], k=k, dims=(1, 2))
        if float(torch.rand((), generator=generator).item()) < 0.5:
            out[i] = torch.flip(out[i], dims=(2,))
        if float(torch.rand((), generator=generator).item()) < 0.5:
            out[i] = torch.flip(out[i], dims=(1,))
    return out.contiguous()


def random_band_mask(
    x: torch.Tensor,
    generator: torch.Generator,
    mask_prob: float = 0.5,
    mask_value: float = 0.0,
) -> torch.Tensor:
    """Independently zero-mask one random channel per image with probability ``mask_prob``."""
    if x.ndim != 4:
        raise ValueError("random_band_mask expects a 4-D (B, C, H, W) tensor")
    if not (0.0 <= mask_prob <= 1.0):
        raise ValueError("mask_prob must lie in [0, 1]")
    out = x.clone()
    n_bands = out.shape[1]
    if n_bands == 0 or mask_prob == 0.0:
        return out
    draws = torch.rand(out.shape[0], generator=generator)
    bands = torch.randint(0, n_bands, (out.shape[0],), generator=generator)
    for i in range(out.shape[0]):
        if float(draws[i].item()) < mask_prob:
            out[i, int(bands[i].item())] = mask_value
    return out.contiguous()


def nt_xent_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """Symmetric normalized-temperature cross-entropy (SimCLR/InfoNCE) loss."""
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("Embeddings must be matching 2-D tensors")
    if z1.shape[0] < 2:
        raise ValueError("InfoNCE needs a batch of at least two samples")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    a = F.normalize(z1, dim=1)
    b = F.normalize(z2, dim=1)
    logits = (a @ b.T) / temperature
    targets = torch.arange(a.shape[0], device=a.device)
    loss_a = F.cross_entropy(logits, targets)
    loss_b = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_a + loss_b)
