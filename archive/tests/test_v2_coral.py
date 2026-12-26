"""Unit tests for Phase 10 CORAL domain adaptation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.coral import CoralAligner  # noqa: E402


def test_coral_aligner_mean_and_covariance_alignment() -> None:
    """Verify CORAL aligns source mean and covariance toward target."""
    rng = np.random.default_rng(42)
    Xs = rng.normal(loc=0.0, scale=1.0, size=(200, 5))
    Xt = rng.normal(loc=3.0, scale=2.5, size=(200, 5))

    coral = CoralAligner(reg=1e-4).fit(Xs, Xt)
    Xs_aligned = coral.transform(Xs)

    assert Xs_aligned.shape == Xs.shape
    assert np.isfinite(Xs_aligned).all()
    assert np.linalg.norm(Xs_aligned.mean(axis=0) - Xt.mean(axis=0)) < 0.05
    cov_diff_before = np.linalg.norm(np.cov(Xs, rowvar=False) - np.cov(Xt, rowvar=False), ord="fro")
    cov_diff_after = np.linalg.norm(np.cov(Xs_aligned, rowvar=False) - np.cov(Xt, rowvar=False), ord="fro")
    assert cov_diff_after < cov_diff_before * 0.05
