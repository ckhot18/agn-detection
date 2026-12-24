# Project handoff: Lensed AGN Detection

> **Historical v1 handoff (superseded).** This file describes the early
> 4,000-object `raw_v1` development dataset and its E1/E2/E3 baseline scores.
> It is retained for provenance.  For the current `raw_v3` 199,996-object study,
> use [`../README.md`](../README.md),
> [`../docs/CURRENT_STATUS.md`](../docs/CURRENT_STATUS.md),
> [`EVIDENCE_SYNTHESIS.md`](EVIDENCE_SYNTHESIS.md), and
> [`lens_physics_v3/LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md).

## Purpose and current state

This repository develops reproducible binary classifiers for simulated lensed
AGN in five-band `g,r,i,z,y`, 41 x 41 FITS cutouts. It is a scientific baseline
project, not yet a blind-test challenge submission.

The central result is a robustness warning: the E1 v1 feature representation
has strong mixed-pipeline random-split scores but fails to transfer between the
two simulation pipelines. Never present the random-split scores alone as
evidence of robust lens finding.

| Topic | Current conclusion |
|---|---|
| E2 Extra Trees, mixed split | ROC-AUC 0.940; AP 0.921 |
| E3 gradient boosting, mixed split | ROC-AUC 0.951; AP 0.937 |
| E4 cross-pipeline transfer | Near chance: ROC-AUC 0.417 to 0.500 |
| Pipeline prediction from E1 | ROC-AUC about 0.987 |
| Most promising E1 subgroup | Brightness, but directional and exploratory |
| Astronomy-aware candidates | Diagnostics only; no classifier has used them |

## Preserve these immutable artefacts

Do not overwrite frozen v1 baselines or historical experiment results:

- `data/processed/e1_features.parquet`
- `reports/e2_experiment.json`, `reports/e3_experiment.json`, saved v1 models,
  and saved importance outputs
- `experiments/E4_cross_domain/outputs_v1/`
- `experiments/E5_feature_ablation/outputs_v1/`
- `experiments/E6_band_ablation/outputs_v1/`
- `experiments/E7A_brightness_decomposition/outputs_v1/`
- `experiments/E7B_domain_analysis/outputs_v1/`
- `experiments/E7C_astronomy_aware_features/outputs_poc_v2/`
- `experiments/E8A_detection_visual_audit/outputs_v1/`

New work must use a fresh versioned output directory and fail instead of
overwriting. Raw data, models, submission files, logs, caches, and known
incomplete superseded output directories are intentionally ignored by Git.

## Data

The local small dataset has 4,000 objects: 2,000 SLSim and 2,000 SIMCT, each
balanced between 1,000 lenses and 1,000 non-lenses. Every object has one FITS
cutout in each of five bands. FITS data is local and not versioned.

Established limitations:

- Headers do not establish calibrated units, zero points, PSFs, pixel scale,
  useful WCS, or sub-pixel band registration.
- E1 `background` and `noise_mad` are image statistics, not calibrated sky or
  noise measurements.
- File names, IDs, target labels, and pipeline names must never enter model X.
- Matching pixel shape/shared coordinates does not prove aligned bands.

## Architecture

```text
FITS cutouts -> manifest validation -> E1 feature extraction -> strict
56-feature object table -> object-level split -> model / experiment outputs
                                             |
                                             +-> E7C candidate diagnostics
```

| Path | Responsibility |
|---|---|
| `src/lensed_agn/fits_io.py` | FITS image reading and complete five-band object paths |
| `src/lensed_agn/manifest.py` | band completeness/duplicate and label-consistency validation |
| `src/lensed_agn/features.py` | frozen E1 definitions and finite-value handling |
| `src/lensed_agn/schema.py` | exact ordered 56-feature allow-list |
| `src/lensed_agn/splitting.py` | reproducible object-level partitions/manifests |
| `src/lensed_agn/evaluation.py` | binary metrics and operating-point metrics |
| `src/lensed_agn/provenance.py` | hashes, versions, commands, and Git SHA |
| `src/lensed_agn/source_detection.py` | E7C uncalibrated candidate diagnostics |

## Completed experiments

### E1: frozen feature table

E1 v1 has ten features per band plus six five-band stack features: finite-image
median/background, robust scatter/noise MAD, peak statistic, positive residual
sum, two fixed-pixel aperture sums, centroid offsets, ellipticity, radial RMS,
and stack peak geometry. Historical names are retained, but no measurement is
called calibrated photometry, a calibrated noise map, a source catalogue, or a
conventional combined S/N. See `reports/audits/BASELINE_HARDENING_REPORT.md`.

### E2 and E3: hardened classical baselines

- E2 is Extra Trees; E3 is histogram gradient boosting.
- `scripts/train_e2_baseline.py` and `scripts/train_e3_gradient_boosting.py`
  are hardened v2 entry points: they save feature schema/order/hash, split
  manifests, hashes, environment, Git SHA, and command.
- E3 v2 selects iteration count only on a development validation partition and
  refits on all development objects before one final test evaluation.
- Both mixed-domain scores are baselines only.

### E4: the key cross-pipeline result

Frozen E1 v1 and fixed models were trained on one pipeline (1,600 objects),
validated on its held-out 400 objects, and tested on all 2,000 objects from the
other pipeline.

| Direction | Extra Trees ROC-AUC | HGB ROC-AUC |
|---|---:|---:|
| SLSim to SIMCT | 0.500 | 0.417 |
| SIMCT to SLSim | 0.481 | 0.466 |

Within-pipeline validation remains high (ROC-AUC 0.933 to 0.989). Source-only
90%-precision thresholds also do not transfer. E4 is therefore a domain-shift
failure, not a simple capacity issue. Main report:
`experiments/E4_cross_domain/EXPERIMENT_REPORT.md`.

### E5 and E6: feature and band ablations

E5 assigns actual E1 features to background/noise, brightness, morphology,
position, and stack geometry. Brightness is the only isolated group with
modest cross-domain signal: HGB ROC-AUC 0.572 SLSim-to-SIMCT and 0.593 in the
reverse direction. Background/noise is strong in random validation but poor in
transfer. E6 finds no universally robust band. These exploratory results do
not justify automatic feature or band removal.

### E7A and E7B: brightness and domain signatures

- E7A: SLSim-to-SIMCT peak SNR is strongest (HGB ROC-AUC 0.649; bootstrap CI
  0.625 to 0.672). SIMCT-to-SLSim small aperture is strongest (Extra Trees
  ROC-AUC 0.607; CI 0.582 to 0.631). The asymmetry is scientifically important.
- E7B: E1 predicts pipeline at ROC-AUC about 0.987 overall and about 0.989
  within either lens class. Multiple modest differences combine; the result
  does not prove a particular feature is an artefact.

### E7C and E8A: candidate-detection diagnostics

E7C runs `Background2D`, fixed 3-RMS segmentation, and `DAOStarFinder` in
unknown image units on 100 objects. It deliberately does not deblend or
cross-match bands without PSF/alignment evidence.

E8A audits frozen E7C settings on 40 new stratified objects, all 200 band
images. Each object panel contains original, background, residual, RMS,
smoothed detection image, segmentation, DAO candidates, and segmentation
centroids. The audit finds 14 images with no segmentation candidate, 45 with
no DAO candidate, 174 descriptive extended-area flags, plus edge/blend and
background-gradient examples. These are algorithm observations, not confirmed
false detections, astronomical sources, or lensed images.

## Testing and reproducibility

Run the synthetic, data-independent test suite with:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

It covers non-finite/constant images, bad bands and shapes, duplicate records,
contradictory labels, feature schema enforcement, object splitting, and source
detection boundaries. At this handoff: `14 passed`.

## Published history

| Commit | Meaning |
|---|---|
| `c334c3b` | E1-E3 hardening and reproducibility |
| `6b8894a` | E4 cross-domain experiment |
| `9452b71` | E5/E6 ablations |
| `e788017` | project documentation |
| `9076db2` | E7A-E7C diagnostics/results |
| `a2ff19c` | E4-E6 reproducibility outputs |

The next commit should contain E8A, this handoff, README updates, and the
repository ignore rules. Before starting work, run `git status --short`; do not
add FITS data, models, logs, or temporary output directories.

## Challenge-readiness gap

The project does not yet have:

1. Full-scale ingestion beyond the 4,000-object small dataset.
2. A blind-test manifest builder that does not parse class/pipeline from names.
3. A validated prediction/export command in the organiser-required schema.
4. Confirmed official scoring, execution, and submission requirements.
5. A spatial five-band image-model baseline suitable for the 4 GB GPU.
6. Domain-robust evaluation for each eventual submission model.

## Recommended continuation plan

### Phase A: submission contract and ingestion

1. Obtain the exact metric, submission schema, execution limits, and challenge
   availability from the organisers.
2. Implement blind-test-safe FITS grouping and prediction export, with a
   fixture/dry run and strict one-score-per-object validation.
3. Add tests for training-style and blind-test-style file names.

### Phase B: scale responsibly

1. Check disk space before acquiring larger data.
2. Extract E1 streaming object by object; never load all raw cutouts at once.
3. Re-run mixed and leave-pipeline-out evaluation with persisted manifests.

### Phase C: spatial baseline

1. Add a compact five-channel CNN with on-demand FITS loading, deterministic
   augmentation, checkpointing, and a batch size compatible with 4 GB VRAM.
2. Compare it against all-56 E1 and brightness-only E1 on the same splits.
3. Do not tune against target-domain labels.

### Phase D: E1 v2 only after validation

Scale E7C only after injection/recovery or truth-association work establishes
split/merge, edge, PSF, and registration behavior. E1 v2 must be separately
versioned and must not alter E1 v1.

## Fast entry points

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\extract_e1_features.py
.venv\Scripts\python.exe scripts\train_e2_baseline.py
.venv\Scripts\python.exe scripts\train_e3_gradient_boosting.py
.venv\Scripts\python.exe scripts\reproduce_v1_baselines.py --output-dir path\to\new_directory
.venv\Scripts\python.exe experiments\E7C_astronomy_aware_features\run_poc.py
.venv\Scripts\python.exe experiments\E8A_detection_visual_audit\run_visual_audit.py
```

## Non-negotiable rules for future work

- Never use filenames, IDs, labels, or pipeline as predictive X.
- Never select a model or threshold against a target test set.
- Never call E1 statistics calibrated photometry/noise without evidence.
- Never call detected maxima confirmed sources.
- Preserve exact split, model, feature, and provenance records.
- Prefer small predeclared experiments over untracked tuning.
- Update this handoff after every material result or submission change.
