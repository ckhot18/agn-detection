"""Tests for agreement-aware fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.shift_aware_fusion_v3 import (
    FUSION_RULES,
    agreement_weights,
    align_predictions,
    fuse,
    rank_normalize,
)


def test_rank_normalize_spans_unit_interval() -> None:
    """The smallest score maps to 0 and the largest to 1."""
    out = rank_normalize(np.array([3.0, -1.0, 7.0, 5.0]))
    assert out.min() == 0.0 and out.max() == 1.0
    assert len(np.unique(out)) == 4


def test_rank_normalize_averages_ties() -> None:
    """Tied values share the mean rank."""
    out = rank_normalize(np.array([1.0, 1.0, 2.0]))
    assert out[0] == pytest.approx(out[1])
    assert out[2] == 1.0


def test_rank_normalize_rejects_bad_input() -> None:
    """Empty and multi-dimensional inputs are rejected."""
    with pytest.raises(ValueError):
        rank_normalize(np.array([]))
    with pytest.raises(ValueError):
        rank_normalize(np.ones((2, 2)))


def test_agreement_weights_extremes() -> None:
    """Identical ranks give weight one; opposite ranks give zero."""
    ranks = np.array([0.0, 0.5, 1.0])
    assert np.allclose(agreement_weights(ranks, ranks), 1.0)
    assert np.allclose(agreement_weights(ranks, 1.0 - ranks), [0.0, 1.0, 0.0])
    middle = agreement_weights(np.array([0.5]), np.array([0.0]))
    assert middle[0] == pytest.approx(0.5)


def test_agreement_weights_validate_input() -> None:
    """Shapes must match and ranks must be in [0, 1]."""
    with pytest.raises(ValueError):
        agreement_weights(np.array([0.5]), np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        agreement_weights(np.array([1.5]), np.array([0.5]))


def test_fuse_member_rules_return_members() -> None:
    """The single-member rules are exact copies."""
    c = np.array([0.1, 0.9, 0.4])
    f = np.array([0.2, 0.3, 0.8])
    assert np.allclose(fuse(c, f, "cnn_only"), c)
    assert np.allclose(fuse(c, f, "feature_only"), f)


def test_fuse_fixed_weights_are_convex_combinations() -> None:
    """Fixed blends keep the [0, 1] range and the expected ordering."""
    c = np.array([0.0, 1.0])
    f = np.array([1.0, 0.0])
    assert np.allclose(fuse(c, f, "fixed_0.5"), [0.5, 0.5])
    assert np.allclose(fuse(c, f, "fixed_0.6"), [0.6, 0.4])


def test_fuse_agreement_trusts_cnn_when_members_agree() -> None:
    """Perfect agreement reproduces the CNN ranking."""
    c = np.array([0.1, 0.7, 0.9])
    assert np.allclose(fuse(c, c.copy(), "agreement_weighted"), c)


def test_fuse_unknown_rule_raises() -> None:
    """An unknown rule is an error."""
    with pytest.raises(ValueError):
        fuse(np.array([0.5]), np.array([0.5]), "magic")


def test_align_predictions_joins_and_checks_labels() -> None:
    """Matching tables are joined one-to-one; disagreeing labels raise."""
    feature = pd.DataFrame(
        {
            "object_id": ["a", "b"],
            "label": [1, 0],
            "pipeline_code": ["D1", "D1"],
            "class_code": ["L", "N"],
            "prob": [0.9, 0.1],
        }
    )
    cnn = pd.DataFrame({"object_id": ["a", "b"], "label": [1, 0], "prob": [0.8, 0.2]})
    merged = align_predictions(feature, cnn)
    assert list(merged.columns) == [
        "object_id",
        "label",
        "pipeline_code",
        "class_code",
        "prob_feature",
        "prob_cnn",
    ]
    assert len(merged) == 2
    bad = cnn.assign(label=[0, 0])
    with pytest.raises(ValueError, match="labels"):
        align_predictions(feature, bad)


def test_fusion_rules_registry() -> None:
    """Every advertised rule is implemented and unique."""
    assert len(FUSION_RULES) == len(set(FUSION_RULES))
    for rule in FUSION_RULES:
        assert np.isfinite(fuse(np.array([0.2, 0.8]), np.array([0.6, 0.4]), rule)).all()
