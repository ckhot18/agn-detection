"""Tests for the combined pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import scripts.combined_pipeline_v3 as combined
from lensed_agn.lens_features import LENS_FEATURE_NAMES
from scripts.combined_pipeline_v3 import cnn_tta_ensemble, moment_matched_predictions


def _features(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Feature table indexed by object ID with labels and metadata."""
    rng = np.random.default_rng(seed)
    ids = [f"obj_{i}" for i in range(n)]
    labels = np.tile([0, 1], n // 2)
    frame = pd.DataFrame(
        rng.normal(size=(n, len(LENS_FEATURE_NAMES))), columns=list(LENS_FEATURE_NAMES)
    )
    frame.insert(0, "object_id", ids)
    frame.insert(1, "label", labels)
    frame.insert(2, "pipeline_code", "D1")
    frame.insert(3, "class_code", np.where(labels == 1, "L", "N"))
    return frame.set_index("object_id", drop=False)


def test_moment_matched_predictions_aligns_target_to_source() -> None:
    """Target moments are matched before prediction, and outputs are valid."""
    features = _features()
    ids = features.index.tolist()
    train_ids, test_ids = ids[:60], ids[60:]
    model = LogisticRegression(max_iter=1000)
    model.fit(
        features.loc[train_ids, list(LENS_FEATURE_NAMES)].to_numpy(),
        features.loc[train_ids, "label"].to_numpy(),
    )
    probs = moment_matched_predictions(features, train_ids, test_ids, model)
    assert probs.shape == (60,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_moment_matching_does_not_change_when_target_equals_source() -> None:
    """If target moments already equal the source, matching is near-identity."""
    features = _features()
    ids = features.index.tolist()
    model = LogisticRegression(max_iter=1000)
    model.fit(
        features.loc[ids, list(LENS_FEATURE_NAMES)].to_numpy(),
        features.loc[ids, "label"].to_numpy(),
    )
    plain = model.predict_proba(features.loc[ids, list(LENS_FEATURE_NAMES)].to_numpy())[:, 1]
    matched = moment_matched_predictions(features, ids, ids, model)
    assert np.allclose(plain, matched, atol=1e-8)


def test_cnn_tta_ensemble_averages_seeds(tmp_path, monkeypatch) -> None:
    """The ensemble is the mean of the per-seed TTA probabilities."""
    monkeypatch.setattr(combined, "ROOT", tmp_path)
    template = "reports/seed_{seed}/predictions_{setting}.parquet"
    ids = ["a", "b", "c", "d"]
    labels = [0, 1, 0, 1]
    for seed, offset in ((1, 0.0), (2, 0.2)):
        path = tmp_path / template.format(seed=seed, setting="MIXED")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "object_id": ids,
                "label": labels,
                "prob_plain": np.full(4, 0.4 + offset),
                "prob_dihedral_tta": np.array([0.1, 0.6, 0.3, 0.8]) + offset,
            }
        ).to_parquet(path, index=False)
    out = cnn_tta_ensemble("MIXED", (1, 2), template=template)
    assert list(out.columns) == ["object_id", "label", "prob_cnn"]
    expected = np.array([0.1, 0.6, 0.3, 0.8]) + 0.1
    assert np.allclose(out["prob_cnn"], expected)


def test_cnn_tta_ensemble_rejects_missing_seed(tmp_path, monkeypatch) -> None:
    """A missing seed file fails instead of being silently skipped."""
    monkeypatch.setattr(combined, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        cnn_tta_ensemble("MIXED", (5,), template="reports/seed_{seed}/predictions_{setting}.parquet")


def test_cnn_tta_ensemble_rejects_label_disagreement(tmp_path, monkeypatch) -> None:
    """Seeds that disagree on labels are an error."""
    monkeypatch.setattr(combined, "ROOT", tmp_path)
    template = "reports/seed_{seed}/predictions_{setting}.parquet"
    for seed, labels in ((1, [0, 1]), (2, [0, 0])):
        path = tmp_path / template.format(seed=seed, setting="MIXED")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"object_id": ["a", "b"], "label": labels, "prob_dihedral_tta": [0.2, 0.7]}
        ).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="labels"):
        cnn_tta_ensemble("MIXED", (1, 2), template=template)
