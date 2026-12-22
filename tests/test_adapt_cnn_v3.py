"""Tests for AdaBN test-time adaptation helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.adapt_cnn_v3 import (
    adapt_bn_statistics,
    collect_bn_modules,
    evaluate_arm,
    reset_bn_stats,
)


def _bn_loader(n: int = 512, channels: int = 3, shift: float = 2.0) -> DataLoader:
    """Return a loader of (input, dummy label) batches with a known offset."""
    torch.manual_seed(0)
    x = torch.randn(n, channels, 8, 8) + shift
    y = torch.zeros(n)
    return DataLoader(TensorDataset(x, y), batch_size=128, shuffle=False)


def test_collect_and_reset_bn_modules() -> None:
    """Every BN layer is found, reset, and switched to cumulative mode."""
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.Conv2d(4, 5, 3, padding=1),
        nn.BatchNorm2d(5),
    )
    modules = collect_bn_modules(model)
    assert len(modules) == 2
    # Perturb the statistics first so the reset is observable.
    for module in modules:
        module.running_mean.fill_(9.0)
        module.running_var.fill_(4.0)
        module.num_batches_tracked.fill_(7)
    reset_bn_stats(model)
    for module in modules:
        assert module.training is True
        assert module.momentum is None
        assert module.num_batches_tracked.item() == 0
        assert torch.allclose(module.running_mean, torch.zeros_like(module.running_mean))
        assert torch.allclose(module.running_var, torch.ones_like(module.running_var))


def test_adapt_bn_statistics_recovers_shifted_data_statistics() -> None:
    """After AdaBN the BN running stats match the adaptation data, not the old ones."""
    torch.manual_seed(0)
    bn = nn.BatchNorm2d(3)
    bn.running_mean.fill_(0.0)
    bn.running_var.fill_(1.0)
    loader = _bn_loader(shift=2.0)
    adapt_bn_statistics(bn, loader, torch.device("cpu"))

    x = torch.cat([batch for batch, _ in loader], dim=0)
    data_mean = x.mean(dim=(0, 2, 3))
    data_var = x.var(dim=(0, 2, 3), unbiased=False)
    assert torch.allclose(bn.running_mean, data_mean, atol=1e-3)
    assert torch.allclose(bn.running_var, data_var, rtol=0.05, atol=1e-3)
    assert bn.training is False  # restored to eval after adaptation


def test_adaptation_changes_predictions_on_shifted_inputs() -> None:
    """Adapting to shifted data changes the outputs on those same inputs."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(3 * 8 * 8, 1))
    loader = _bn_loader(shift=3.0)
    x = torch.cat([batch for batch, _ in loader], dim=0)
    with torch.no_grad():
        before = model(x)
    adapt_bn_statistics(model, loader, torch.device("cpu"))
    with torch.no_grad():
        after = model(x)
    assert not torch.allclose(before, after)


def test_evaluate_arm_reports_expected_keys() -> None:
    """The per-arm row contains ranking, calibration, and threshold metrics."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    prob = np.clip(0.5 + 0.2 * y + rng.normal(0, 0.1, 200), 0.01, 0.99)
    row = evaluate_arm("source", "MIXED", y, prob, val_threshold=0.5)
    for key in ("roc_auc", "average_precision", "recall_at_fpr_1pct", "brier", "ece_10bins"):
        assert key in row
    for key in ("at_val_th_precision", "at_val_th_recall", "at_val_th_f1", "at_val_th_balanced_accuracy"):
        assert key in row
