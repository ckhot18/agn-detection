"""Schema-agnostic submission construction for the lensed-AGN challenge.

The official submission schema is not published yet, so the writer keeps a
stable core and makes every schema-specific detail a parameter:

- input ID and score columns,
- output column names,
- score transform (``identity``, ``rank``, ``probability``),
- optional clipping and thresholding,
- constant extra columns (for example a survey name),
- an optional required-ID list that fixes coverage and order.

Nothing here knows about filenames, pipeline identity, or the challenge's
metric; predictions come from pixel-only models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ScoreTransform = Literal["identity", "rank", "probability"]


@dataclass(frozen=True)
class SubmissionSpec:
    """Schema description of one submission.

    Attributes:
        id_column: Output name of the object identifier.
        score_column: Output name of the score (or binary prediction).
        score_transform: ``identity``, ``rank`` (average rank scaled to
            [0, 1]), or ``probability`` (clipped to [0, 1]).
        clip_min: Optional lower clip applied after the transform.
        clip_max: Optional upper clip applied after the transform.
        binarize_at: Optional threshold; scores ``>=`` it become 1, else 0.
        extra_columns: Constant columns added to every row.
        sort_by_id: Sort the output by identifier; ignored when
            ``required_ids`` are supplied, which fix the order.
    """

    id_column: str = "object_id"
    score_column: str = "score"
    score_transform: ScoreTransform = "rank"
    clip_min: float | None = None
    clip_max: float | None = None
    binarize_at: float | None = None
    extra_columns: dict[str, str] = field(default_factory=dict)
    sort_by_id: bool = True


def apply_score_transform(scores: np.ndarray, transform: str) -> np.ndarray:
    """Apply a named score transform.

    Args:
        scores: Finite numeric scores.
        transform: ``identity``, ``rank``, or ``probability``.

    Returns:
        Transformed float array of the same length.

    Raises:
        ValueError: For non-finite scores or an unknown transform.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"Expected 1-D scores, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Scores contain NaN or infinite values")
    if transform == "identity":
        return values.copy()
    if transform == "probability":
        return np.clip(values, 0.0, 1.0)
    if transform == "rank":
        if len(values) == 0:
            return values.copy()
        ranks = pd.Series(values).rank(method="average").to_numpy()
        return (ranks - 1.0) / max(len(values) - 1, 1)
    raise ValueError(f"Unknown score transform: {transform!r}")


def build_submission(
    predictions: pd.DataFrame,
    spec: SubmissionSpec,
    id_column: str = "object_id",
    score_column: str = "prob",
    required_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Turn a prediction table into a submission table.

    Args:
        predictions: One row per object with ``id_column`` and ``score_column``.
        spec: Output schema description.
        id_column: Input identifier column.
        score_column: Input score column.
        required_ids: Optional exact set of expected IDs.  When given, the
            output covers exactly these IDs in this order.

    Returns:
        DataFrame with ``spec.id_column``, ``spec.score_column`` and any extra
        constant columns.

    Raises:
        ValueError: On missing columns, duplicate or null IDs, non-finite
            scores, ID set mismatch with ``required_ids``, or output-name
            collisions.
    """
    for column in (id_column, score_column):
        if column not in predictions.columns:
            raise ValueError(f"Prediction table missing column {column!r}")
    frame = predictions[[id_column, score_column]].copy()
    frame[id_column] = frame[id_column].astype(str)
    if frame[id_column].isna().any():
        raise ValueError("Identifier column contains null values")
    if frame[id_column].duplicated().any():
        raise ValueError("Identifier column contains duplicate values")

    if required_ids is not None:
        required = [str(x) for x in required_ids]
        if len(set(required)) != len(required):
            raise ValueError("required_ids contains duplicates")
        missing = set(required) - set(frame[id_column])
        extra = set(frame[id_column]) - set(required)
        if missing or extra:
            raise ValueError(
                f"ID mismatch with required_ids: {len(missing)} missing, {len(extra)} extra"
            )
        frame = frame.set_index(id_column).loc[required].reset_index()

    scores = apply_score_transform(frame[score_column].to_numpy(), spec.score_transform)
    if spec.clip_min is not None:
        scores = np.maximum(scores, spec.clip_min)
    if spec.clip_max is not None:
        scores = np.minimum(scores, spec.clip_max)
    if spec.binarize_at is not None:
        scores = (scores >= spec.binarize_at).astype(int)

    out = pd.DataFrame(
        {
            spec.id_column: frame[id_column].to_numpy(),
            spec.score_column: scores,
        }
    )
    for name, value in spec.extra_columns.items():
        if name in out.columns:
            raise ValueError(f"Extra column {name!r} collides with an output column")
        out[name] = value
    if required_ids is None and spec.sort_by_id:
        out = out.sort_values(spec.id_column, kind="stable").reset_index(drop=True)
    return out


def write_submission(frame: pd.DataFrame, path: Path) -> Path:
    """Write a submission frame as CSV or parquet based on the file suffix.

    Args:
        frame: Submission table.
        path: Destination path ending in ``.csv``, ``.tsv``, or ``.parquet``.

    Returns:
        The written path.

    Raises:
        ValueError: For an unsupported suffix.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix == ".tsv":
        frame.to_csv(path, index=False, sep="\t")
    elif suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported submission format: {suffix!r}")
    return path


def read_id_list(path: Path, column: str | None = None) -> list[str]:
    """Read an ID list from a text/CSV file.

    Args:
        path: File with one ID per line, or a delimited table.
        column: Column name to read; defaults to the first column.

    Returns:
        IDs as strings, in file order.
    """
    path = Path(path)
    if path.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
        if column is not None:
            if column not in frame.columns:
                raise ValueError(f"Column {column!r} not found in {path}")
            values = frame[column]
        else:
            values = frame.iloc[:, 0]
    else:
        values = pd.Series([line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
    return [str(value) for value in values.tolist()]
