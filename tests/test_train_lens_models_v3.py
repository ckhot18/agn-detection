"""Unit tests for the raw_v3 physics-informed training/evaluation script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lensed_agn.lens_datasets import (
    build_feature_set_specs,
    materialize_split_matrices,
    prepare_feature_tables,
    split_row_indices,
)
from lensed_agn.lens_features import FEATURE_GROUPS, LENS_FEATURE_NAMES
from lensed_agn.schema import E1_FEATURE_NAMES
from scripts.train_lens_models_v3 import ABLATION_FEATURE_SETS, MAIN_FEATURE_SETS


def test_feature_set_specs_have_expected_sizes_and_coverage() -> None:
    specs = build_feature_set_specs()
    assert len(specs["e1_56"]) == len(E1_FEATURE_NAMES) == 56
    assert len(specs["lens_115"]) == len(LENS_FEATURE_NAMES) == 115
    assert len(specs["e1_lens_171"]) == 171
    for group_name in FEATURE_GROUPS:
        assert len(specs[group_name]) == len(FEATURE_GROUPS[group_name])
    assert len(specs["lens_physics_core"]) == 90
    for name in (*MAIN_FEATURE_SETS, *ABLATION_FEATURE_SETS):
        assert len(specs[name]) == len(set(specs[name])), f"duplicate in {name}"
    # Every physics-core column is a lens feature and excludes background/brightness.
    excluded = set(FEATURE_GROUPS["background_noise"]) | set(FEATURE_GROUPS["brightness"])
    included_names = {column for _, column in specs["lens_physics_core"]}
    assert included_names == set(LENS_FEATURE_NAMES) - excluded


def test_materialize_split_matrices_selects_sources_and_rows() -> None:
    e1_matrix = np.arange(12, dtype=float).reshape(4, 3)
    lens_matrix = np.arange(12, 24, dtype=float).reshape(4, 3)
    spec = [("e1", "e_a"), ("lens", "l_b")]
    row_indices = {"train": np.array([0, 2]), "test": np.array([1, 3])}
    matrices, names = materialize_split_matrices(
        spec,
        e1_matrix,
        lens_matrix,
        {"e_a": 1},
        {"l_b": 2},
        row_indices,
    )
    assert names == ["e1::e_a", "lens::l_b"]
    assert matrices["train"].shape == (2, 2)
    assert matrices["train"][:, 0].tolist() == [1.0, 7.0]
    assert matrices["train"][:, 1].tolist() == [14.0, 20.0]
    assert matrices["test"][:, 0].tolist() == [4.0, 10.0]

    lens_only, plain_names = materialize_split_matrices(
        [("lens", "l_b")],
        e1_matrix,
        lens_matrix,
        {"e_a": 1},
        {"l_b": 2},
        row_indices,
    )
    assert plain_names == ["l_b"]
    assert lens_only["test"][:, 0].tolist() == [17.0, 23.0]


def test_prepare_tables_aligns_by_object_id_and_rejects_bad_metadata(tmp_path: Path) -> None:
    ids = ["obj_b", "obj_a", "obj_c"]
    pipeline = ["D1", "D2", "D1"]
    class_code = ["L", "N", "N"]
    label = [1, 0, 0]

    def make_frame(order: list[int], lens: bool) -> pd.DataFrame:
        data: dict[str, object] = {
            "object_id": [ids[i] for i in order],
            "pipeline_code": [pipeline[i] for i in order],
            "class_code": [class_code[i] for i in order],
            "label": [label[i] for i in order],
        }
        feature_names = LENS_FEATURE_NAMES if lens else E1_FEATURE_NAMES
        for j, name in enumerate(feature_names):
            data[name] = [float(i * 10 + j) for i in order]
        return pd.DataFrame(data)

    lens_df = make_frame([0, 1, 2], lens=True)
    e1_df = make_frame([2, 0, 1], lens=False)
    lens_path = tmp_path / "lens.parquet"
    e1_path = tmp_path / "e1.parquet"
    splits_path = tmp_path / "splits.json"
    lens_df.to_parquet(lens_path, index=False)
    e1_df.to_parquet(e1_path, index=False)
    splits_path.write_text(json.dumps({"settings": {}}), encoding="utf-8")

    meta, e1_matrix, lens_matrix, e1_index, lens_index, _ = prepare_feature_tables(
        e1_path, lens_path, splits_path
    )
    assert meta["object_id"].tolist() == ids
    # E1 row 0 must correspond to lens-table row obj_b (i=0), not its original row.
    assert e1_matrix[0, e1_index[E1_FEATURE_NAMES[0]]] == pytest.approx(0.0)
    assert lens_matrix[1, lens_index[LENS_FEATURE_NAMES[0]]] == pytest.approx(10.0)

    e1_bad = e1_df.copy()
    e1_bad.loc[e1_bad["object_id"] == "obj_a", "label"] = 1
    e1_bad.to_parquet(e1_path, index=False)
    with pytest.raises(ValueError, match="disagrees"):
        prepare_feature_tables(e1_path, lens_path, splits_path)

    rows = split_row_indices(meta, ["obj_c", "obj_a"])
    assert rows.tolist() == [2, 1]
    with pytest.raises(ValueError, match="missing"):
        split_row_indices(meta, ["unknown_object"])
