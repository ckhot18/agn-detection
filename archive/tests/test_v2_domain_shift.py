"""Unit tests for Phase 6 domain-shift diagnostics on raw_v2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import (  # noqa: E402
    benjamini_hochberg,
    build_feature_groups,
    compute_cohens_d,
    compute_domain_statistics,
    compute_joint_group_permutation_importance,
    make_pipeline_model,
)


def test_feature_groups_partition_and_counts() -> None:
    """Verify exact 4-group partition of the 56 E1 features."""
    groups = build_feature_groups(E1_FEATURE_NAMES)
    assert len(groups["background_noise"]) == 10
    assert len(groups["brightness_intensity"]) == 23
    assert len(groups["shape_morphology"]) == 10
    assert len(groups["spatial_peaks"]) == 13
    all_feats = [f for fs in groups.values() for f in fs]
    assert len(all_feats) == 56
    assert set(all_feats) == set(E1_FEATURE_NAMES)


def test_cohens_d_and_bh_fdr() -> None:
    """Verify Cohen's d direction (mean_D2 - mean_D1)/pooled_std and BH-FDR."""
    d1 = np.array([1.0, 2.0, 3.0, 4.0])
    d2 = np.array([3.0, 4.0, 5.0, 6.0])
    d = compute_cohens_d(d1, d2)
    assert d > 0.0
    assert d == pytest.approx(2.0 / np.std(d1, ddof=1))

    pvals = np.array([0.001, 0.04, 0.50, 0.90])
    adj = benjamini_hochberg(pvals)
    assert np.all((adj >= 0.0) & (adj <= 1.0))
    assert adj[0] == pytest.approx(0.004)
    assert adj[3] == pytest.approx(0.90)


def test_domain_stats_and_joint_group_permutation() -> None:
    """Verify domain statistics and joint group permutation importance."""
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame({f: rng.normal(0.0, 1.0, size=n) for f in E1_FEATURE_NAMES})
    df["pipeline_code"] = ["D1"] * 20 + ["D2"] * 20
    df["label"] = ([0, 1] * 10) + ([0, 1] * 10)
    df["pipeline_target"] = df["pipeline_code"].map({"D1": 0, "D2": 1})
    # Make g_background strongly discriminative
    df.loc[df["pipeline_code"] == "D2", "g_background"] += 3.0

    groups = build_feature_groups(E1_FEATURE_NAMES)
    f2g = {f: g for g, fs in groups.items() for f in fs}
    stats = compute_domain_statistics(df, list(E1_FEATURE_NAMES), f2g)
    assert set(stats["population"].unique()) == {"all", "lens_only", "non_lens_only"}
    assert len(stats) == 56 * 3

    X = df.loc[:, list(E1_FEATURE_NAMES)].to_numpy()
    y = df["pipeline_target"].to_numpy()
    model = make_pipeline_model("logreg", seed=42)
    model.fit(X, y)

    g_imp = compute_joint_group_permutation_importance(
        model, X, y, list(E1_FEATURE_NAMES), groups, n_repeats=5, seed=42
    )
    assert len(g_imp) == 4
    assert g_imp.iloc[0]["group"] == "background_noise"
