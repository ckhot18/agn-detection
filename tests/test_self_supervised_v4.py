"""Tests for masked-band self-supervised pilot utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from lensed_agn.self_supervised import (
    nt_xent_loss,
    random_band_mask,
    random_dihedral,
    stratified_train_subset,
)


def test_stratified_train_subset_is_balanced_deterministic_and_scoped() -> None:
    rows = []
    for pipe in ("D1", "D2"):
        for cls in ("L", "N"):
            for i in range(10):
                rows.append(
                    {
                        "object_id": f"{pipe}_{cls}_{i:02d}",
                        "pipeline_code": pipe,
                        "class_code": cls,
                    }
                )
    meta = pd.DataFrame(rows)
    ids = stratified_train_subset(meta, max_objects=12, seed=42)
    assert len(ids) == 12
    assert len(set(ids)) == 12
    assert set(ids).issubset(set(meta["object_id"]))
    chosen = meta[meta["object_id"].isin(ids)]
    assert chosen.groupby(["pipeline_code", "class_code"]).size().to_dict() == {
        ("D1", "L"): 3,
        ("D1", "N"): 3,
        ("D2", "L"): 3,
        ("D2", "N"): 3,
    }
    assert np.array_equal(ids, stratified_train_subset(meta, 12, seed=42))
    assert not np.array_equal(ids, stratified_train_subset(meta, 12, seed=101))
    # Input order is preserved.
    order = {oid: i for i, oid in enumerate(meta["object_id"])}
    assert list(order[oid] for oid in ids) == sorted(order[oid] for oid in ids)

    all_ids = stratified_train_subset(meta, max_objects=1000, seed=42)
    assert len(all_ids) == len(meta)
    with pytest.raises(ValueError, match="max_objects"):
        stratified_train_subset(meta, 0, seed=42)
    with pytest.raises(ValueError, match="min_per_stratum"):
        stratified_train_subset(meta, 2, seed=42, min_per_stratum=1)
    with pytest.raises(ValueError, match="Duplicate"):
        stratified_train_subset(pd.concat([meta, meta.iloc[:1]]), 4, seed=42)


def test_random_dihedral_and_band_mask_are_reproducible_and_shape_preserving() -> None:
    torch.manual_seed(0)
    x = torch.arange(3 * 5 * 4 * 4, dtype=torch.float32).reshape(3, 5, 4, 4)
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    y1 = random_dihedral(x, g1)
    y2 = random_dihedral(x, g2)
    assert y1.shape == x.shape
    assert torch.equal(y1, y2)
    for i in range(3):
        assert torch.equal(torch.sort(y1[i].flatten()).values, torch.sort(x[i].flatten()).values)
    with pytest.raises(ValueError, match="4-D"):
        random_dihedral(x[0], g1)

    m1 = random_band_mask(x, torch.Generator().manual_seed(11), mask_prob=1.0)
    assert m1.shape == x.shape
    for i in range(3):
        masked = (m1[i] == 0).all(dim=(1, 2)).sum().item()
        assert masked == 1
        intact = (m1[i] != 0).any(dim=(1, 2)).sum().item()
        assert intact == 4
    no_mask = random_band_mask(x, torch.Generator().manual_seed(11), mask_prob=0.0)
    assert torch.equal(no_mask, x)
    with pytest.raises(ValueError, match="mask_prob"):
        random_band_mask(x, torch.Generator().manual_seed(11), mask_prob=1.5)
    with pytest.raises(ValueError, match="4-D"):
        random_band_mask(x[0], torch.Generator().manual_seed(11))


def test_nt_xent_loss_prefers_aligned_views_and_validates() -> None:
    torch.manual_seed(3)
    z = torch.randn(8, 16)
    aligned = nt_xent_loss(z, z)
    shuffled = nt_xent_loss(z, z[torch.randperm(8)])
    assert aligned.ndim == 0
    assert aligned < shuffled
    assert float(aligned) > 0.0

    z1 = torch.randn(8, 16, requires_grad=True)
    loss = nt_xent_loss(z1, torch.randn(8, 16, requires_grad=True))
    loss.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()
    with pytest.raises(ValueError, match="two samples"):
        nt_xent_loss(torch.randn(1, 4), torch.randn(1, 4))
    with pytest.raises(ValueError, match="temperature"):
        nt_xent_loss(torch.randn(4, 4), torch.randn(4, 4), temperature=0.0)
    with pytest.raises(ValueError, match="matching"):
        nt_xent_loss(torch.randn(4, 4), torch.randn(4, 5))
