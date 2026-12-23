"""Tests for the near-duplicate grouped sensitivity analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.leakage_sensitivity_v3 import clean_ids, cross_boundary_groups


def _groups() -> pd.DataFrame:
    """Three groups: one pure, one train/test, one train/val/test."""
    return pd.DataFrame(
        {
            "object_id": ["a1", "a2", "b1", "b2", "c1", "c2", "c3"],
            "leakage_group_id": ["A", "A", "B", "B", "C", "C", "C"],
            "group_size": [2, 2, 2, 2, 3, 3, 3],
        }
    )


def test_cross_boundary_groups_detects_multi_split_groups() -> None:
    """Only groups spanning more than one split are returned."""
    split_of = {
        "a1": "train",
        "a2": "train",
        "b1": "train",
        "b2": "test",
        "c1": "train",
        "c2": "val",
        "c3": "test",
    }
    assert cross_boundary_groups(_groups(), split_of) == {"B", "C"}


def test_cross_boundary_groups_ignores_objects_outside_setting() -> None:
    """Objects absent from the setting do not create false leakage."""
    split_of = {"a1": "train", "a2": "train", "b1": "train"}
    assert cross_boundary_groups(_groups(), split_of) == set()


def test_clean_ids_drops_every_member_of_leaking_groups() -> None:
    """All members of a leaking group are removed, not only the test ones."""
    ids = ["a1", "a2", "b1", "b2", "keep"]
    assert clean_ids(ids, _groups(), {"B"}) == ["a1", "a2", "keep"]


def test_clean_ids_with_no_leaking_groups_is_identity() -> None:
    """Nothing is dropped when no group leaks."""
    ids = ["a1", "b1", "c1"]
    assert clean_ids(ids, _groups(), set()) == ids


def test_group_membership_is_independent_of_order() -> None:
    """The cleaned list preserves the input order of surviving objects."""
    ids = ["b2", "a1", "b1", "a2"]
    cleaned = clean_ids(ids, _groups(), {"B"})
    assert cleaned == ["a1", "a2"]
    assert np.array_equal(cleaned, np.array(["a1", "a2"]))
