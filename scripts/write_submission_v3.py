"""Submission writer CLI for the lensed-AGN challenge.

The official schema is unpublished, so everything schema-specific is a flag.
The default is a rank score in ``[0, 1]`` keyed by ``object_id``::

    python scripts/write_submission_v3.py \
        --predictions experiments/lens_v3/MIXED/lens_115/hist_gb/test_predictions.parquet \
        --out submissions/submission.csv

When the organisers publish their schema (column names, ID list, metric), only
the flags need to change - no model code.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.submission import (  # noqa: E402
    SubmissionSpec,
    build_submission,
    read_id_list,
    write_submission,
)


def run(
    predictions_path: Path,
    out_path: Path,
    id_column: str = "object_id",
    score_column: str = "prob",
    out_id_column: str = "object_id",
    out_score_column: str = "score",
    transform: str = "rank",
    clip_min: float | None = None,
    clip_max: float | None = None,
    binarize_at: float | None = None,
    required_ids_path: Path | None = None,
    required_ids_column: str | None = None,
    extra_columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build and write one submission from a prediction table.

    Args:
        predictions_path: Parquet/CSV with at least an ID and a score column.
        out_path: Destination ``.csv``, ``.tsv`` or ``.parquet``.
        id_column: Input ID column.
        score_column: Input score column.
        out_id_column: Output ID column name.
        out_score_column: Output score column name.
        transform: ``identity``, ``rank`` or ``probability``.
        clip_min: Optional lower clip.
        clip_max: Optional upper clip.
        binarize_at: Optional threshold producing 0/1 predictions.
        required_ids_path: Optional file listing the exact expected IDs.
        required_ids_column: Column of the required-ID file, if tabular.
        extra_columns: Constant columns to add.

    Returns:
        The written submission DataFrame.
    """
    suffix = predictions_path.suffix.lower()
    if suffix == ".parquet":
        predictions = pd.read_parquet(predictions_path)
    elif suffix in {".csv", ".tsv"}:
        predictions = pd.read_csv(
            predictions_path, sep="\t" if suffix == ".tsv" else ","
        )
    else:
        raise ValueError(f"Unsupported prediction format: {suffix!r}")
    required_ids = (
        read_id_list(required_ids_path, required_ids_column)
        if required_ids_path is not None
        else None
    )
    spec = SubmissionSpec(
        id_column=out_id_column,
        score_column=out_score_column,
        score_transform=transform,  # type: ignore[arg-type]
        clip_min=clip_min,
        clip_max=clip_max,
        binarize_at=binarize_at,
        extra_columns=extra_columns or {},
        sort_by_id=required_ids is None,
    )
    submission = build_submission(
        predictions,
        spec,
        id_column=id_column,
        score_column=score_column,
        required_ids=required_ids,
    )
    write_submission(submission, out_path)
    print(f"[submission] wrote {len(submission)} rows -> {out_path}")
    return submission


def main() -> None:
    """CLI entry point for the submission writer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id-column", default="object_id")
    parser.add_argument("--score-column", default="prob")
    parser.add_argument("--out-id-column", default="object_id")
    parser.add_argument("--out-score-column", default="score")
    parser.add_argument(
        "--transform", default="rank", choices=["identity", "rank", "probability"]
    )
    parser.add_argument("--clip-min", type=float, default=None)
    parser.add_argument("--clip-max", type=float, default=None)
    parser.add_argument("--binarize-at", type=float, default=None)
    parser.add_argument("--required-ids", type=Path, default=None)
    parser.add_argument("--required-ids-column", default=None)
    parser.add_argument(
        "--extra-column",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Constant column added to every row (repeatable).",
    )
    args = parser.parse_args()
    extra: dict[str, str] = {}
    for item in args.extra_column:
        if "=" not in item:
            parser.error(f"--extra-column expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        extra[name] = value
    run(
        predictions_path=args.predictions,
        out_path=args.out,
        id_column=args.id_column,
        score_column=args.score_column,
        out_id_column=args.out_id_column,
        out_score_column=args.out_score_column,
        transform=args.transform,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        binarize_at=args.binarize_at,
        required_ids_path=args.required_ids,
        required_ids_column=args.required_ids_column,
        extra_columns=extra,
    )


if __name__ == "__main__":
    main()
