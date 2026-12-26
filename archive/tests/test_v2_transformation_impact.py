"""Unit tests for Phase 9 transformation impact and paired bootstrap analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import build_feature_groups  # noqa: E402
from run_transformation_impact_v2 import compute_feature_impact  # noqa: E402


def test_compute_feature_impact_alignment_and_finiteness() -> None:
    """Verify feature-impact table aligns object_ids and produces finite values."""
    rng = np.random.default_rng(42)
    n = 10
    base = pd.DataFrame({f: rng.normal(0.0, 1.0, size=n) for f in E1_FEATURE_NAMES})
    base["object_id"] = [f"D1_L{i:08d}" for i in range(n)]
    arm_b = base.copy()
    arm_b["g_background"] += 0.5
    arm_c = base.copy()
    arm_c["g_noise_mad"] *= 2.0

    groups = build_feature_groups(E1_FEATURE_NAMES)
    f2g = {f: g for g, fs in groups.items() for f in fs}
    impact = compute_feature_impact(
        {
            "original": base,
            "background_subtraction_only": arm_b,
            "background_subtraction_plus_noise_normalization": arm_c,
        },
        f2g,
    )
    assert len(impact) == 56 * 2
    assert np.isfinite(impact[["orig_median", "trans_median", "mean_change", "median_change"]].to_numpy()).all()
