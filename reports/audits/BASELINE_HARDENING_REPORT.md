# E1-E3 baseline hardening report

## Scope and preservation guarantee

This hardening pass leaves these v1 artefacts untouched:

- `data/processed/e1_features.parquet`
- `reports/e2_experiment.json` and `reports/e3_experiment.json`
- `models/e2_extra_trees.joblib` and `models/e3_hist_gradient_boosting.joblib`
- `reports/e2_feature_importance.csv`

New execution defaults use `*_v2` file names and refuse to overwrite their own output paths. No E2 v2 or E3 v2 model was trained during this pass.

Post-hardening integrity fingerprints (SHA-256) for the preserved v1 artefacts are:

| Artefact | SHA-256 |
|---|---|
| `e1_features.parquet` | `7595BFC75EB8402C660E6278743ABA786E9B200E1D8C1FA720254F77DB31A6FB` |
| `e2_experiment.json` | `AFC98C0B522CC8CC349C1226096B7794A2583E7C5881BB5897560C2699A0D4F5` |
| `e3_experiment.json` | `CA0009DD760701D2F9F8C4C2F76D4D22A7406D1FA875B707B26CEDC6890E35F0` |
| `e2_extra_trees.joblib` | `C1A6C40583AEE3DDFF4DD99FAC9836528852EF3914ED5B22D8C3FA9B55345B2D` |
| `e3_hist_gradient_boosting.joblib` | `EC0FEE1391575306E4DF9508D78C15608701BA1D66B2E63C2505ED6413F96151` |
| `e2_feature_importance.csv` | `836171E138B5302D79065A9B3F0891B8A23E4C9072601A40B6109A75499F5A54` |

## Numerical robustness

`extract_features` now sanitises every input image at its public boundary. `NaN`, `+inf`, and `-inf` pixels become unavailable (`NaN`) before background estimation; they never become enormous finite values. If a band has no finite pixels, the function raises a clear `ValueError` rather than manufacturing measurements. A constant finite image is accepted: its median is the constant value, its robust scatter is `EPS=1e-6`, and all residual/shape/peak measurements are finite zeros. A final finite-value assertion protects against overflow or unexpected dynamic range.

Historical E1 feature definitions and names are unchanged. Their correct meanings are:

- `background`: image median of finite pixels, **not** verified sky background.
- `noise_mad`: MAD-derived image scatter, **not** a calibrated noise map.
- central apertures: fixed-pixel residual sums, **not** calibrated aperture photometry.
- `radial_rms`: positive-residual second-moment size, **not** a radial profile.
- peak count: thresholded local-maximum count, **not** an astronomical source catalogue.
- `stack_peak_snr`: mean of five MAD-standardised residual maps, **not** conventional combined S/N.

## Schema and leakage guard

`lensed_agn.schema` defines the exact ordered 56-column E1 allow-list and its SHA-256 schema hash. New training refuses unknown columns, missing E1 columns, duplicate object IDs, non-binary targets, NaNs, and infinities. Thus an unexpected future numeric metadata field cannot silently enter `X`.

`lensed_agn.manifest` now rejects, rather than silently drops, objects with missing or duplicate bands; it also checks contradictory targets before completeness filtering.

The hardened E1 extractor also writes a versioned E1 report containing its deterministic/no-seed declaration, ordered feature list and schema hash, input manifest hash, output-table hash, command, Git SHA, and package versions.

## Reproducibility and split persistence

`lensed_agn.splitting` sorts by `object_id` before a seeded stratified object split and verifies no overlap. E2 v2/E3 v2 write an ID-level split manifest. Their reports record:

- command, seed, model configuration, and feature names/order;
- feature-schema hash;
- SHA-256 hashes of the feature table, input FITS manifest, and split manifest;
- Git SHA; Python/platform; NumPy, pandas, SciPy, scikit-learn, Astropy, Photutils, and joblib versions.

## E3 v2 protocol

Historical E3 v1 used hidden training-only early stopping: approximately 2,560 objects supplied model fitting while E2 v1 saw 3,200. This remains documented as a v1 comparability limitation and its stored result is unchanged.

E3 v2 creates a sealed test split first. It splits the remaining development objects into train and validation partitions, evaluates fixed iteration candidates by validation average precision, selects the best count, then trains a fresh model for that count on **all** development objects before exactly one test evaluation. Test data therefore does not select the iteration count, and the final E3 v2 model has the same development-data access as E2 v2.

## Tests and developer dependency

`requirements-dev.txt` adds pytest without altering runtime requirements. The synthetic-only test suite covers finite sanitisation, all-invalid and constant images, missing/extra/mismatched bands, duplicate bands, contradictory labels, explicit schema enforcement, split reproducibility, and train/test object disjointness. It does not read the challenge dataset.

## Reproducing v1

The v1 outputs themselves remain the authoritative historical baseline. To create new, isolated copies of the original E2/E3 algorithms from frozen `e1_features.parquet`, use:

```powershell
.venv\Scripts\python scripts\reproduce_v1_baselines.py --output-dir path\to\new_empty_directory
```

The utility refuses an existing output directory and never targets a v1 artefact path. Exact binary identity still depends on the original dependency versions and feature table.

## Not changed

No feature definition was altered. No E4 work, classifier, production model, feature-importance analysis, or cross-pipeline experiment was added. The pipeline/domain-shift finding from the independent audit remains an open scientific risk requiring its listed experiments.
