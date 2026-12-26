# Archived `raw_v2` Work

This directory holds the superseded `raw_v2` development phase (4,000-object
small dataset). It is kept for provenance and is **not** part of the current
`raw_v3` main results or default test suite.

## Layout

- `scripts/`: v2-only entry points. `train_baselines_v2.py` and
  `create_splits_v2.py` are the archived originals; their reusable helpers now
  live in `scripts/modeling_common.py` and `src/lensed_agn/splitting.py`.
- `tests/`: v2 unit tests. They are excluded from default collection by
  `pytest.ini` (`testpaths = tests`). Run explicitly with
  `python -m pytest archive/tests -q` if needed.
- `reports/`: v2 reports, summary tables, and figures. Heavy prediction
  parquet files are not tracked; fetch them from the release bundle if needed.
- `experiments/`: v2 predictions and checkpoints. Prediction arrays and model
  checkpoints are gitignored/untracked and kept locally or in the release
  bundle; small configs, metrics, and summaries remain tracked.
- `data/`: local-only `raw_v2`, `interim_v2`, and `processed_v2` data
  (gitignored). Move or symlink them here when running archived scripts.

## What stayed current

- `src/lensed_agn/lens_features_v2.py` and `scripts/extract_lens_features_v2.py`
  remain because later feature sets build on them (`test_lens_features_v2.py`
  stays in the active suite).
- `scripts/modeling_common.py` and `src/lensed_agn/splitting.py` hold shared
  modeling and split helpers imported by current v3/v4 scripts.

## Heavy artifacts

Heavy predictions/checkpoints are not stored in Git. See
[`docs/RELEASES.md`](../docs/RELEASES.md) for the packaging/fetch workflow.
