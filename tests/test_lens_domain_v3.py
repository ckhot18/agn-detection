"""Unit tests for lens-feature domain-separability diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_lens_domain_v3 import (
    compute_univariate_domain_stats,
    summarize_domain_stats_by_group,
)


def test_univariate_domain_stats_detects_shifted_and_unshifted_features() -> None:
    rng = np.random.default_rng(0)
    n = 80
    pipeline = np.array(["D1", "D2"] * (n // 2))
    label = np.tile([0, 0, 1, 1], n // 4)
    meta = pd.DataFrame(
        {
            "object_id": [f"obj_{i}" for i in range(n)],
            "pipeline_code": pipeline,
            "class_code": np.where(label == 1, "L", "N"),
            "label": label,
        }
    )
    shifted = np.where(pipeline == "D1", -1.0, 1.0) + rng.normal(0.0, 0.05, size=n)
    unshifted = rng.normal(0.0, 1.0, size=n)
    matrix = np.column_stack([shifted, unshifted])

    stats = compute_univariate_domain_stats(
        meta, matrix, feature_names=("g_background", "g_ellipticity")
    )
    assert len(stats) == 6
    assert set(stats["subset"]) == {"overall", "lens_only", "non_lens_only"}
    overall = stats[stats["subset"] == "overall"].set_index("feature")
    assert overall.loc["g_background", "ks_stat"] > 0.9
    assert overall.loc["g_background", "univariate_domain_auc"] > 0.99
    assert overall.loc["g_background", "ks_fdr"] < 1e-3
    assert abs(overall.loc["g_ellipticity", "univariate_domain_auc"] - 0.5) < 0.25
    assert overall["ks_fdr"].between(0.0, 1.0).all()

    grouped = summarize_domain_stats_by_group(stats)
    assert len(grouped) == 6  # 3 subsets x 2 feature groups
    overall_group = grouped[grouped["subset"] == "overall"].set_index("group")
    assert overall_group["n_features"].sum() == 2
    assert overall_group["max_ks"].max() > 0.9
    assert overall_group["fraction_fdr_below_0_05"].between(0.0, 1.0).all()
