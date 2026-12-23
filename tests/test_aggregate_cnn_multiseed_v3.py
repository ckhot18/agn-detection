"""Tests for multi-seed CNN aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.aggregate_cnn_multiseed_v3 as agg
from scripts.aggregate_cnn_multiseed_v3 import (
    discover_seeds,
    load_seed_predictions,
    summarize_multiseed,
)


def _predictions(n: int = 200, seed: int = 0, quality: float = 1.0) -> pd.DataFrame:
    """Synthetic prediction table whose score tracks the label with noise."""
    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], n // 2)
    probs = 0.5 + quality * 0.35 * (labels - 0.5) + rng.normal(0, 0.15, n)
    probs = np.clip(probs, 1e-3, 1 - 1e-3)
    return pd.DataFrame(
        {
            "object_id": [f"obj_{i}" for i in range(n)],
            "pipeline_code": "D1",
            "class_code": np.where(labels == 1, "L", "N"),
            "label": labels,
            "prob": probs,
        }
    ).set_index("object_id")


def test_discover_seeds_sorts_existing_runs(tmp_path) -> None:
    """Only seeds with a saved prediction file are returned, sorted."""
    template = "experiments/{config}/{setting}/seed_{seed}/test_predictions.parquet"
    for seed in (5, 3):
        path = tmp_path / template.format(config="cnn4", setting="MIXED", seed=seed)
        path.parent.mkdir(parents=True)
        _predictions(seed=seed).reset_index().to_parquet(path)
    assert discover_seeds(tmp_path, template, "cnn4", "MIXED") == [3, 5]
    assert discover_seeds(tmp_path, template, "cnn4", "D1_TO_D2") == []


def test_load_seed_predictions_requires_identical_objects_and_labels(tmp_path) -> None:
    """Mismatched IDs or labels across seeds raise a clear error."""
    template = "experiments/{config}/{setting}/seed_{seed}/test_predictions.parquet"
    for seed in (1, 2):
        path = tmp_path / template.format(config="cnn4", setting="MIXED", seed=seed)
        path.parent.mkdir(parents=True)
        _predictions(seed=seed).reset_index().to_parquet(path)
    tables = load_seed_predictions(tmp_path, template, "cnn4", "MIXED", [1, 2])
    assert set(tables) == {1, 2}

    bad_ids = _predictions(seed=2)
    bad_ids.index = [f"other_{i}" for i in range(len(bad_ids))]
    path = tmp_path / template.format(config="cnn4", setting="MIXED", seed=2)
    bad_ids.rename_axis("object_id").reset_index().to_parquet(path)
    with pytest.raises(ValueError, match="different objects"):
        load_seed_predictions(tmp_path, template, "cnn4", "MIXED", [1, 2])

    bad_labels = _predictions(seed=2)
    bad_labels["label"] = 1 - bad_labels["label"]
    bad_labels.reset_index().to_parquet(path)
    with pytest.raises(ValueError, match="labels"):
        load_seed_predictions(tmp_path, template, "cnn4", "MIXED", [1, 2])


def test_load_seed_predictions_rejects_missing_seed(tmp_path) -> None:
    """A missing seed file is an error, not a silent skip."""
    template = "experiments/{config}/{setting}/seed_{seed}/test_predictions.parquet"
    with pytest.raises(ValueError, match="Missing"):
        load_seed_predictions(tmp_path, template, "cnn4", "MIXED", [1])


def test_summarize_multiseed_mean_sd_and_ensemble() -> None:
    """Seeds are averaged and the ensemble equals the mean probability."""
    tables = {
        1: _predictions(seed=1, quality=1.0),
        2: _predictions(seed=2, quality=0.8),
        3: _predictions(seed=3, quality=0.6),
    }
    per_seed, summary, ensemble = summarize_multiseed(tables)
    assert len(per_seed) == 3
    assert summary.iloc[0]["n_seeds"] == 3
    assert summary.iloc[0]["roc_auc_mean"] == pytest.approx(per_seed["roc_auc"].mean())
    assert summary.iloc[0]["roc_auc_sd"] == pytest.approx(per_seed["roc_auc"].std(ddof=1))
    expected = np.mean([tables[s]["prob"].to_numpy() for s in (1, 2, 3)], axis=0)
    assert np.allclose(ensemble["prob"], expected)
    # Averaging three informative seeds should beat the weakest one.
    assert summary.iloc[0]["ensemble_roc_auc"] > per_seed["roc_auc"].min()


def test_summarize_multiseed_single_seed_has_zero_sd() -> None:
    """A single seed reports SD 0 and an ensemble equal to itself."""
    table = _predictions(seed=7)
    per_seed, summary, ensemble = summarize_multiseed({7: table})
    assert summary.iloc[0]["roc_auc_sd"] == 0.0
    assert summary.iloc[0]["ensemble_roc_auc"] == pytest.approx(per_seed.iloc[0]["roc_auc"])
    assert np.allclose(ensemble["prob"], table["prob"].to_numpy())


def test_run_aggregation_end_to_end(tmp_path, monkeypatch) -> None:
    """The CLI core writes the expected artifacts for one available setting."""
    fake_root = tmp_path / "repo"
    for seed in (1, 2):
        path = fake_root / f"experiments/cnn_v3/cnn4/MIXED/seed_{seed}/test_predictions.parquet"
        path.parent.mkdir(parents=True)
        _predictions(seed=seed).reset_index().to_parquet(path)
    monkeypatch.setattr(agg, "ROOT", fake_root)
    out_dir = tmp_path / "reports"
    report = agg.run_aggregation(out_dir=out_dir, config="cnn4", n_boot=20, seed=0)
    assert "MIXED" in report["settings"]
    assert (out_dir / "multiseed_cnn_summary.csv").is_file()
    assert (out_dir / "multiseed_cnn_per_seed.csv").is_file()
    assert (out_dir / "multiseed_cnn_ensemble_deltas.csv").is_file()
    summary = pd.read_csv(out_dir / "multiseed_cnn_summary.csv")
    assert summary.iloc[0]["setting"] == "MIXED"
    assert summary.iloc[0]["n_seeds"] == 2
