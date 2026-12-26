# Data and Prediction Artifact Releases

Raw challenge data stay local (`data/`, `archive/data/`, both gitignored).
Heavy prediction, feature-table, embedding, and model-checkpoint artifacts
(`.parquet`, `.pt`, `.npy`, `.joblib`, ...) are also untracked and gitignored.
Small configs, metrics, summary CSVs/JSON, figures, and Markdown reports stay
in Git.

## Package locally

From the repository root:

```powershell
python scripts/package_prediction_release.py
```

This writes:

- `release/prediction_artifacts_manifest.csv` — relative path, byte size, and
  SHA-256 for every heavy artifact under `experiments/`, `reports/`,
  `archive/experiments/`, `archive/reports/`, and `models/`.
- `release/prediction_artifacts_part01.zip` and
  `release/prediction_artifacts_part02.zip` — `ZIP_STORED` shards of the same
  files (about 2.3 GB total), preserving repository-relative paths. Shards are
  capped at 1500 MiB by default, below GitHub Releases' 2 GiB per-asset limit.
  A small bundle produces a single `prediction_artifacts.zip`; use
  `--max-shard-mib` to change the cap.

Use `--manifest-only` to refresh only the manifest. Delete older generated
archives in `release/` when the shard count changes. `release/` is gitignored.

## Upload status (2026-12-26)

The archive shards and manifest are ready for external storage, but **no GitHub
Release upload was performed** in this session because the environment has no
`gh` CLI/authentication. Upload the shards and manifest as release assets, for
example under tag `data-artifacts-2026-12-26`, or place them in another trusted
external store and update the URLs in this document.

Suggested GitHub CLI commands (run after `gh auth login`):

```powershell
gh release create data-artifacts-2026-12-26 release/prediction_artifacts_part01.zip release/prediction_artifacts_part02.zip release/prediction_artifacts_manifest.csv --title "Prediction artifacts (2026-12-26)" --notes "Heavy prediction and model artifacts; see docs/RELEASES.md."
```

## Fetch and verify

For a local bundle (for example after downloading the release assets):

```powershell
python scripts/fetch_prediction_release.py --archive release/prediction_artifacts_part01.zip release/prediction_artifacts_part02.zip --manifest release/prediction_artifacts_manifest.csv
```

For the GitHub Release URLs (once uploaded):

```powershell
python scripts/fetch_prediction_release.py --archive-url https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_part01.zip https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_part02.zip --manifest-url https://github.com/ckhot18/agn-detection/releases/download/data-artifacts-2026-12-26/prediction_artifacts_manifest.csv
```

The fetch script accepts one or more archive shards, rejects path traversal,
extracts files to their original paths, and verifies every manifest entry's
size and SHA-256. It does not overwrite tracked summary CSVs unless they appear
in the manifest.

## Scope note

The MIT license covers source code only. Challenge data and data-derived
artifacts remain subject to the challenge organizers' terms; see
[`../README.md`](../README.md#data-access-and-terms) and
[`../reports/DATA_TERMS_CORRESPONDENCE_LOG.md`](../reports/DATA_TERMS_CORRESPONDENCE_LOG.md).
