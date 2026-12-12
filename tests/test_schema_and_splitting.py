import numpy as np
import pandas as pd
import pytest

from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash, validate_feature_frame
from lensed_agn.splitting import object_train_test_split, split_manifest


def feature_frame(n=20):
    frame = pd.DataFrame({name: np.arange(n, dtype=float) for name in E1_FEATURE_NAMES})
    frame.insert(0, "object_id", [f"obj_{i:03d}" for i in range(n)])
    frame.insert(1, "target", [i % 2 for i in range(n)])
    frame["pipeline"] = ["SLSim" if i % 3 else "SIMCT" for i in range(n)]
    return frame


def test_exact_schema_returns_ordered_allow_list_and_stable_hash():
    frame = feature_frame()
    assert validate_feature_frame(frame) == list(E1_FEATURE_NAMES)
    assert feature_schema_hash() == feature_schema_hash(list(E1_FEATURE_NAMES))


def test_unknown_numeric_metadata_and_nonfinite_features_are_rejected():
    frame = feature_frame()
    frame["future_numeric_metadata"] = 1.0
    with pytest.raises(ValueError, match="unsupported"):
        validate_feature_frame(frame)
    frame = feature_frame()
    frame.loc[0, E1_FEATURE_NAMES[0]] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_feature_frame(frame)


def test_object_split_is_reproducible_and_has_no_overlap():
    frame = feature_frame(40).sample(frac=1.0, random_state=8)
    train_a, test_a = object_train_test_split(frame, test_size=0.25, seed=91)
    train_b, test_b = object_train_test_split(frame.sample(frac=1.0, random_state=9), test_size=0.25, seed=91)
    assert set(train_a.object_id) == set(train_b.object_id)
    assert set(test_a.object_id) == set(test_b.object_id)
    assert not (set(train_a.object_id) & set(test_a.object_id))
    manifest = split_manifest(train_a, test_a)
    assert not manifest.object_id.duplicated().any()
