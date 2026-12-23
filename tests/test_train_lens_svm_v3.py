"""Tests for the SVM baselines."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.train_lens_svm_v3 import (
    decision_scores,
    fit_svm,
    platt_scale,
    stratified_subsample,
)


def _data(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two mildly overlapping Gaussian classes with pipeline-like strata."""
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    X = rng.normal(size=(n, 6)) + y[:, None] * 1.2
    strata = np.where(np.arange(n) % 2 == 0, "D1", "D2")
    return X, y, strata


def test_stratified_subsample_size_and_coverage() -> None:
    """The cap is respected and every stratum appears."""
    _, y, strata = _data(2000)
    idx = stratified_subsample(y, strata, n=400, seed=0)
    assert len(idx) <= 400
    assert len(idx) == len(set(idx.tolist()))
    assert set(strata[idx]) == {"D1", "D2"}


def test_stratified_subsample_noop_when_small() -> None:
    """A cap above the sample size returns everything."""
    _, y, strata = _data(100)
    assert np.array_equal(stratified_subsample(y, strata, n=0), np.arange(100))
    assert np.array_equal(stratified_subsample(y, strata, n=1000), np.arange(100))


def test_stratified_subsample_deterministic() -> None:
    """A fixed seed gives the same subset."""
    _, y, strata = _data(1000)
    a = stratified_subsample(y, strata, n=200, seed=7)
    b = stratified_subsample(y, strata, n=200, seed=7)
    assert np.array_equal(a, b)


def test_stratified_subsample_rejects_length_mismatch() -> None:
    """Strata must align with labels."""
    with pytest.raises(ValueError):
        stratified_subsample(np.zeros(10), np.array(["a"] * 5), n=4)


@pytest.mark.parametrize("kind", ["linear", "rbf"])
def test_fit_svm_separates_synthetic_classes(kind: str) -> None:
    """Both SVM variants learn a clearly separable problem."""
    X, y, _ = _data(400)
    model = fit_svm(X, y, kind, seed=0)
    scores = decision_scores(model, X)
    assert scores.shape == (400,)
    assert roc_auc_score(y, scores) > 0.85


def test_fit_svm_rejects_unknown_kind() -> None:
    """Only the two documented kernels exist."""
    X, y, _ = _data(50)
    with pytest.raises(ValueError):
        fit_svm(X, y, "poly")


def test_platt_scale_is_monotone_and_bounded() -> None:
    """Calibration preserves order and stays in (0, 1)."""
    rng = np.random.default_rng(0)
    train_scores = rng.normal(size=200)
    y_train = (train_scores + rng.normal(0, 0.5, 200) > 0).astype(int)
    scores = np.linspace(-3, 3, 50)
    probs = platt_scale(train_scores, y_train, scores)
    assert np.all((probs > 0) & (probs < 1))
    assert np.all(np.diff(probs) > 0)
