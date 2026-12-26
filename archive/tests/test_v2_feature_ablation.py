"""Unit tests for Phase 7 feature-group ablation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from run_domain_shift_v2 import build_feature_groups  # noqa: E402
from run_feature_ablation_v2 import build_ablation_configs  # noqa: E402


def test_build_ablation_configs_counts_and_disjointness() -> None:
    """Verify all 9 ablation configs have exact feature counts and no metadata."""
    groups = build_feature_groups(E1_FEATURE_NAMES)
    configs = build_ablation_configs(groups)
    assert len(configs) == 9
    assert len(configs["all_features"]) == 56
    assert len(configs["without_background_noise"]) == 46
    assert len(configs["without_brightness_intensity"]) == 33
    assert len(configs["without_shape_morphology"]) == 46
    assert len(configs["without_spatial_peaks"]) == 43
    assert len(configs["only_background_noise"]) == 10
    assert len(configs["only_brightness_intensity"]) == 23
    assert len(configs["only_shape_morphology"]) == 10
    assert len(configs["only_spatial_peaks"]) == 13

    for cols in configs.values():
        assert set(cols).issubset(set(E1_FEATURE_NAMES))
        assert len(cols) == len(set(cols))
