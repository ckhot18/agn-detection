"""Tests for target-side feature normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.target_normalization_v3 import (
    TRANSFORMS,
    identity,
    target_moment_match,
    target_quantile_gaussian,
    target_robust,
    target_zscore,
)


def _shifted_sample(seed: int = 0, n: int = 500, d: int = 4) -> np.ndarray:
    """Heavy-tailed sample with non-zero mean and unequal scales."""
    rng = np.random.default_rng(seed)
    return rng.gamma(shape=2.0, scale=3.0, size=(n, d)) - 2.0


def test_identity_returns_target_unchanged() -> None:
    """The control transform is exactly the input."""
    target = _shifted_sample()
    assert np.array_equal(identity(target, target + 1.0), target)


def test_target_zscore_standardises_target() -> None:
    """Mean zero and unit standard deviation per feature."""
    out = target_zscore(_shifted_sample(), _shifted_sample(seed=1))
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-10)


def test_target_robust_centres_median() -> None:
    """The median becomes zero and the IQR becomes one."""
    out = target_robust(_shifted_sample(), _shifted_sample(seed=1))
    assert np.allclose(np.median(out, axis=0), 0.0, atol=1e-10)
    q75, q25 = np.percentile(out, 75, axis=0), np.percentile(out, 25, axis=0)
    assert np.allclose(q75 - q25, 1.0, atol=1e-10)


def test_target_quantile_gaussian_is_standard_normal_like() -> None:
    """The rank transform produces approximately zero mean and unit spread."""
    out = target_quantile_gaussian(_shifted_sample(), _shifted_sample(seed=1))
    assert np.allclose(out.mean(axis=0), 0.0, atol=0.05)
    assert np.allclose(out.std(axis=0), 1.0, atol=0.05)


def test_target_moment_match_equalises_first_two_moments() -> None:
    """Target moments are moved onto the source's."""
    target = _shifted_sample(seed=2) * 2.0 + 5.0
    source = _shifted_sample(seed=3)
    out = target_moment_match(target, source)
    assert np.allclose(out.mean(axis=0), source.mean(axis=0), atol=1e-10)
    assert np.allclose(out.std(axis=0), source.std(axis=0), atol=1e-10)


def test_transforms_are_monotone_per_feature() -> None:
    """Every transform except moment matching preserves per-feature order."""
    target = _shifted_sample(seed=4)
    for name in ("target_zscore", "target_robust", "target_quantile_gaussian"):
        out = TRANSFORMS[name](target, target)
        for j in range(target.shape[1]):
            order_in = np.argsort(target[:, j])
            order_out = np.argsort(out[:, j])
            assert np.array_equal(order_in, order_out), name


def test_transform_registry_is_complete() -> None:
    """The registry contains the control and every implemented transform."""
    assert set(TRANSFORMS) == {
        "none",
        "target_zscore",
        "target_robust",
        "target_quantile_gaussian",
        "target_moment_match",
    }
    with pytest.raises(KeyError):
        TRANSFORMS["not_a_transform"]
