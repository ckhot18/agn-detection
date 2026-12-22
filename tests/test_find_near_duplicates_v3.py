"""Tests for the near-duplicate scan."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.find_near_duplicates_v3 import (
    find_candidate_pairs,
    high_pass_correlation,
    normalize_rows,
    union_find_groups,
)


def test_normalize_rows_is_zero_mean_unit_norm() -> None:
    """Each row is centred and has unit L2 norm."""
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(5, 16)).astype(np.float32)
    out = normalize_rows(matrix)
    assert np.allclose(out.mean(axis=1), 0.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_find_candidate_pairs_finds_duplicate_above_threshold() -> None:
    """A scaled copy is detected, self pairs are excluded, and i < j holds."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=8)
    matrix = np.stack([base, rng.normal(size=8), 2.0 * base, rng.normal(size=8)])
    normalized = normalize_rows(matrix)
    pairs = find_candidate_pairs(normalized, threshold=0.99, chunk_rows=2)
    found = {tuple(p) for p in pairs.tolist()}
    assert (0, 2) in found
    assert all(i < j for i, j in found)
    assert len(found) == 1  # the two noise rows are not correlated above 0.99


def test_high_pass_correlation_identical_and_independent() -> None:
    """Identical images give 1; independent noise gives a value near 0."""
    rng = np.random.default_rng(0)
    image = rng.normal(size=(41, 41))
    assert high_pass_correlation(image, image) == pytest.approx(1.0)
    other = rng.normal(size=(41, 41))
    assert abs(high_pass_correlation(image, other)) < 0.2


def test_union_find_groups_merges_chains_deterministically() -> None:
    """Transitive pairs form one component and group IDs are the smallest member."""
    pairs = pd.DataFrame(
        {
            "object_a": ["b", "c", "x"],
            "object_b": ["c", "d", "y"],
        }
    )
    groups = union_find_groups(pairs)
    assert groups["b"] == groups["c"] == groups["d"] == "b"
    assert groups["x"] == groups["y"] == "x"
    assert groups.nunique() == 2


def test_union_find_groups_empty() -> None:
    """No pairs yields an empty mapping."""
    groups = union_find_groups(pd.DataFrame({"object_a": [], "object_b": []}))
    assert groups.empty
