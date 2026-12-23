"""Tests for the schema-agnostic submission writer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lensed_agn.submission import (
    SubmissionSpec,
    apply_score_transform,
    build_submission,
    read_id_list,
    write_submission,
)
from scripts.write_submission_v3 import run


def _predictions(n: int = 6) -> pd.DataFrame:
    """Fake pixel-only model output with shuffled IDs."""
    rng = np.random.default_rng(0)
    ids = [f"obj_{i:03d}" for i in range(n)]
    rng.shuffle(ids)
    return pd.DataFrame({"object_id": ids, "prob": np.linspace(0.05, 0.95, n)})


def test_rank_transform_is_monotone_and_bounded() -> None:
    """Ranks preserve order and span [0, 1]."""
    scores = np.array([3.0, 1.0, 2.0])
    out = apply_score_transform(scores, "rank")
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.all(np.diff(out[np.argsort(scores)]) > 0)


def test_rank_transform_averages_ties() -> None:
    """Tied scores receive the same rank."""
    out = apply_score_transform(np.array([1.0, 1.0, 2.0]), "rank")
    assert out[0] == pytest.approx(out[1])


def test_probability_transform_clips() -> None:
    """Probabilities are clipped into [0, 1]."""
    out = apply_score_transform(np.array([-1.0, 0.5, 2.0]), "probability")
    assert np.allclose(out, [0.0, 0.5, 1.0])


def test_identity_transform_copies() -> None:
    """The identity keeps values and does not alias the input."""
    values = np.array([0.2, 0.7])
    out = apply_score_transform(values, "identity")
    assert np.allclose(out, values)
    out[0] = 99.0
    assert values[0] == 0.2


def test_score_transform_rejects_bad_input() -> None:
    """NaN scores and unknown transforms are errors."""
    with pytest.raises(ValueError):
        apply_score_transform(np.array([0.1, np.nan]), "rank")
    with pytest.raises(ValueError):
        apply_score_transform(np.array([0.1]), "magic")


def test_build_submission_default_schema_sorted_by_id() -> None:
    """The default spec writes object_id/score sorted by identifier."""
    preds = _predictions()
    out = build_submission(preds, SubmissionSpec())
    assert list(out.columns) == ["object_id", "score"]
    assert out["object_id"].is_monotonic_increasing
    assert out["score"].between(0.0, 1.0).all()


def test_build_submission_rejects_duplicate_or_missing_ids() -> None:
    """Duplicate IDs, null IDs and missing columns fail loudly."""
    preds = _predictions()
    with pytest.raises(ValueError, match="duplicate"):
        build_submission(pd.concat([preds, preds.iloc[:1]]), SubmissionSpec())
    null_id = preds.copy()
    null_id.loc[0, "object_id"] = None
    with pytest.raises(ValueError):
        build_submission(null_id, SubmissionSpec())
    with pytest.raises(ValueError, match="missing column"):
        build_submission(preds.drop(columns=["prob"]), SubmissionSpec())


def test_build_submission_required_ids_fix_coverage_and_order() -> None:
    """Required IDs are reordered exactly and mismatches raise."""
    preds = _predictions(4)
    required = list(preds["object_id"])[::-1]
    out = build_submission(preds, SubmissionSpec(), required_ids=required)
    assert list(out["object_id"]) == required
    with pytest.raises(ValueError, match="ID mismatch"):
        build_submission(preds, SubmissionSpec(), required_ids=required[:-1] + ["unknown"])
    with pytest.raises(ValueError, match="ID mismatch"):
        build_submission(preds, SubmissionSpec(), required_ids=required + ["extra"])


def test_build_submission_binarizes_and_clips() -> None:
    """Thresholding produces 0/1 and clipping bounds the score."""
    preds = pd.DataFrame({"object_id": ["a", "b", "c"], "prob": [0.1, 0.6, 0.9]})
    out = build_submission(
        preds,
        SubmissionSpec(score_transform="identity", binarize_at=0.5),
    )
    assert list(out["score"]) == [0, 1, 1]
    clipped = build_submission(
        preds, SubmissionSpec(score_transform="identity", clip_min=0.2, clip_max=0.8)
    )
    assert list(clipped["score"]) == [0.2, 0.6, 0.8]


def test_build_submission_extra_columns_and_collision() -> None:
    """Constant columns are added once and cannot collide."""
    preds = _predictions(3)
    out = build_submission(
        preds, SubmissionSpec(extra_columns={"survey": "LSST"})
    )
    assert (out["survey"] == "LSST").all()
    with pytest.raises(ValueError, match="collides"):
        build_submission(preds, SubmissionSpec(extra_columns={"object_id": "x"}))


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".parquet"])
def test_write_submission_roundtrip(tmp_path, suffix: str) -> None:
    """Every supported format round-trips."""
    frame = build_submission(_predictions(5), SubmissionSpec())
    path = write_submission(frame, tmp_path / f"sub{suffix}")
    assert path.is_file()
    if suffix == ".parquet":
        loaded = pd.read_parquet(path)
    else:
        loaded = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    assert loaded.shape == frame.shape
    assert list(loaded.columns) == list(frame.columns)


def test_write_submission_rejects_unknown_suffix(tmp_path) -> None:
    """An unsupported extension is an error."""
    with pytest.raises(ValueError):
        write_submission(pd.DataFrame({"a": [1]}), tmp_path / "sub.json")


def test_read_id_list_txt_and_csv(tmp_path) -> None:
    """ID lists are read from plain text and tabular files."""
    txt = tmp_path / "ids.txt"
    txt.write_text("a\nb\n\nc\n", encoding="utf-8")
    assert read_id_list(txt) == ["a", "b", "c"]
    csv_path = tmp_path / "ids.csv"
    pd.DataFrame({"candidate_id": ["x", "y"], "other": [1, 2]}).to_csv(csv_path, index=False)
    assert read_id_list(csv_path, "candidate_id") == ["x", "y"]
    assert read_id_list(csv_path) == ["x", "y"]
    with pytest.raises(ValueError):
        read_id_list(csv_path, "missing")


def test_cli_run_with_fake_schema(tmp_path) -> None:
    """The CLI core adapts to a completely different fake schema."""
    preds = _predictions(5)
    pred_path = tmp_path / "preds.parquet"
    preds.to_parquet(pred_path, index=False)
    required = list(preds["object_id"])[::-1]
    required_path = tmp_path / "required.txt"
    required_path.write_text("\n".join(required), encoding="utf-8")
    out_path = tmp_path / "submission.csv"
    frame = run(
        predictions_path=pred_path,
        out_path=out_path,
        out_id_column="candidate_id",
        out_score_column="lens_score",
        transform="probability",
        clip_max=0.9,
        required_ids_path=required_path,
        extra_columns={"survey": "LSST"},
    )
    assert list(frame.columns) == ["candidate_id", "lens_score", "survey"]
    assert list(frame["candidate_id"]) == required
    assert frame["lens_score"].max() <= 0.9
    loaded = pd.read_csv(out_path)
    assert list(loaded.columns) == ["candidate_id", "lens_score", "survey"]
    assert len(loaded) == 5
