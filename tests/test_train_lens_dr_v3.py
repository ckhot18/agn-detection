"""Tests for the domain-randomised feature comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_features import LENS_FEATURE_NAMES
from scripts.train_lens_dr_v3 import (
    merge_renderings,
    rendering_matrix,
    training_matrix,
)


def _tables(n: int = 20, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minimal clean/randomised feature tables with matching IDs."""
    rng = np.random.default_rng(seed)
    ids = [f"obj_{i}" for i in range(n)]
    labels = np.tile([0, 1], n // 2)
    base = pd.DataFrame(
        rng.normal(size=(n, len(LENS_FEATURE_NAMES))), columns=list(LENS_FEATURE_NAMES)
    )
    base.insert(0, "object_id", ids)
    base.insert(1, "pipeline_code", "D1")
    base.insert(2, "class_code", np.where(labels == 1, "L", "N"))
    base.insert(3, "label", labels)
    randomized = base[["object_id", *LENS_FEATURE_NAMES]].copy()
    randomized.loc[:, list(LENS_FEATURE_NAMES)] += 1.0
    return base, randomized


def test_merge_renderings_suffixes_and_covers_all_objects() -> None:
    """Both renderings are present for every object."""
    base, randomized = _tables()
    merged = merge_renderings(base, randomized)
    assert len(merged) == len(base)
    assert f"{LENS_FEATURE_NAMES[0]}_dr" in merged.columns
    assert merged.index.name == "object_id"


def test_merge_renderings_rejects_partial_coverage() -> None:
    """A randomised table missing objects is an error."""
    base, randomized = _tables()
    with pytest.raises(ValueError, match="coverage"):
        merge_renderings(base, randomized.iloc[:-3])


def test_training_matrix_conditions() -> None:
    """base/dr_only differ, and base_plus_dr doubles the rows."""
    base, randomized = _tables()
    merged = merge_renderings(base, randomized)
    ids = base["object_id"].tolist()
    X_base, y = training_matrix(merged, ids, "base")
    X_dr, y_dr = training_matrix(merged, ids, "dr_only")
    X_both, y_both = training_matrix(merged, ids, "base_plus_dr")
    assert X_base.shape == X_dr.shape == (len(ids), len(LENS_FEATURE_NAMES))
    assert not np.allclose(X_base, X_dr)
    assert X_both.shape == (2 * len(ids), len(LENS_FEATURE_NAMES))
    assert len(y_both) == 2 * len(y) and np.array_equal(y_both[: len(y)], y)
    assert np.array_equal(y, y_dr)


def test_training_matrix_rejects_unknown_condition() -> None:
    """Only the three documented conditions exist."""
    base, randomized = _tables()
    merged = merge_renderings(base, randomized)
    with pytest.raises(ValueError):
        training_matrix(merged, base["object_id"].tolist(), "magic")


def test_rendering_matrix_renderings() -> None:
    """Clean and randomised test matrices are the two renderings."""
    base, randomized = _tables()
    merged = merge_renderings(base, randomized)
    ids = base["object_id"].tolist()[:5]
    clean = rendering_matrix(merged, ids, "clean")
    dr = rendering_matrix(merged, ids, "randomized")
    assert clean.shape == dr.shape == (5, len(LENS_FEATURE_NAMES))
    assert np.allclose(dr - clean, 1.0)
    with pytest.raises(ValueError):
        rendering_matrix(merged, ids, "blurred")
