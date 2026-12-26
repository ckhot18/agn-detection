# Reproducing the Results

This file contains the long command list moved out of the top-level
[`README.md`](../README.md). All commands are PowerShell commands run from the
repository root unless stated otherwise. They assume the challenge data are
already available at `data/raw/all_data` (see [Data access and terms](../README.md#data-access-and-terms)
and [`reports/CHALLENGE_CONTEXT.md`](../reports/CHALLENGE_CONTEXT.md)).

These commands regenerate report and experiment artifacts in place. Run them on
a branch or in a copy if you want to compare regenerated outputs with the saved
ones. Saved per-seed test predictions were produced with the frozen split files;
do not regenerate those with a different seed. Heavy prediction tables and model
checkpoints are not tracked in Git; restore them from the release bundle as
described in [`RELEASES.md`](RELEASES.md). Superseded v2 scripts and artifacts
live under [`../archive/`](../archive/README.md).

## 0. Environment and tests

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For the tested package versions, see `requirements-lock.txt`. Saved `.joblib`
models require `scikit-learn==1.8.0`; the lock file pins it because newer
versions fail to unpickle some saved artifacts. For the CNN scripts, install a
PyTorch build matching your hardware from <https://pytorch.org>; it is not
pinned because the right wheel depends on the GPU. Training on CPU is possible
but slow.

## 1. Dataset audit, manifest, HDF5 archive, and splits

Prerequisites: raw FITS files in `data/raw/all_data` with the file layout
described in [`reports/CHALLENGE_CONTEXT.md`](../reports/CHALLENGE_CONTEXT.md)
and [`reports/dataset_audit_v3/audit_report.md`](../reports/dataset_audit_v3/audit_report.md).

```powershell
python scripts/inspect_raw_v3.py
python -m scripts.build_manifest_v3
python scripts/convert_raw_v3_to_hdf5.py
python -m scripts.create_splits_v3
python scripts/create_splits_all_v3.py
python scripts/audit_cutout_pairing_v3.py
python scripts/find_near_duplicates_v3.py
```

`build_manifest_v3` and `create_splits_v3` are run as modules (`python -m`)
because they import helper modules from `scripts/`.
`find_near_duplicates_v3.py` also writes the large, gitignored
`reports/splits_v3/near_duplicate_pairs.csv`. The grouping decision keeps the
frozen object-level splits; see
[`reports/splits_v3/GROUPING_DECISION.md`](../reports/splits_v3/GROUPING_DECISION.md).

## 2. Feature extraction

```powershell
python scripts/extract_e1_features_v3.py
python scripts/extract_lens_features_v3.py
python scripts/extract_lens_features_incomplete_v3.py
python scripts/extract_lens_features_v2.py
python scripts/extract_lens_features_dr_v3.py
```

`extract_lens_features_v2.py` extracts the five later extended features (the
script name is historical); `extract_lens_features_dr_v3.py` extracts the
domain-randomised variants.

Second-generation v4 physics features (83 features: multi-band matched
detection, all-pair multiplet geometry/SED consistency, lens-galaxy-subtracted
arc/ring morphology, azimuthal structure, cross-band coherence, and
scale/texture). Complete objects come from `images_v3.h5`; incomplete objects
use masked FITS extraction with per-object `band_mask`:

```powershell
python scripts/extract_lens_features_v4.py --subset complete --workers 6
python scripts/extract_lens_features_v4.py --subset incomplete --incomplete-workers 12
```

`--subset all` runs both and merges into `data/processed_v3/lens_features_v4_all.parquet`
(masked-band rows keep NaN in `MULTIBAND_REQUIRED_NAMES`). Provenance JSONs are
written under `reports/lens_physics_v4/`.

## 3. CNN training

The three CNN seeds (42, 101, 202) supply predictions used by the paired
feature-versus-CNN comparisons, the fusion and operational diagnostics, and
the combined pipeline. Keep this step before the feature benchmark, whose
comparison plot uses the seed-42 CNN predictions when present.

```powershell
python scripts/train_cnn_v3.py --configs cnn4 --seeds 42 101 202 --num-workers 4
python scripts/aggregate_cnn_multiseed_v3.py --n-boot 1000
```

Outputs are under `experiments/cnn_v3/cnn4/` and `reports/cnn_v3_multiseed/`
(plus the training summary under `reports/cnn_v3/`).

## 4. Main feature benchmark and uncertainty

```powershell
python scripts/train_lens_models_v3.py --n-boot 1000
python scripts/train_lens_multiseed_v3.py --seeds 42 101 202 303 404 --n-boot 1000
python scripts/analyze_lens_v3.py --n-boot-paired 1000
python scripts/train_lens_incomplete_v3.py --seeds 42 --n-boot 1000
python scripts/run_lens_domain_v3.py --n-boot 1000
python scripts/band_ablation_v3.py
python scripts/feature_evidence_v3.py
python scripts/calibrate_lens_v3.py
python scripts/select_robust_features_v3.py
python scripts/operational_evaluation_v3.py
python scripts/physics_vs_fingerprint_v3.py
```

`feature_evidence_v3.py` reads `reports/lens_physics_v3/lens_feature_domain_stats.csv`
written by `run_lens_domain_v3.py`, so keep that order. `calibrate_lens_v3.py`
reads the saved feature models from `experiments/lens_v3/`;
`operational_evaluation_v3.py` and `physics_vs_fingerprint_v3.py` also read
saved seed-42 test predictions.

Second-generation v4 feature benchmark (five HistGB seeds; main sets plus
feature-group ablations; retrieval metrics and seed-42 paired bootstrap):

```powershell
python scripts/train_lens_v4_features.py --suite main --n-boot 1000
python scripts/train_lens_v4_features.py --suite ablation --n-boot 0
```

Predictions are saved under `experiments/lens_v4/{setting}/{feature_set}/seed_{seed}/`
and summaries, ablations, plots, provenance, and `REPORT.md` under
`reports/lens_physics_v4/`. After the main and ablation runs exist, adding
`--skip-existing --n-boot 0` to the ablation command regenerates
`summary_ablation.csv`, `ablation_heatmap.png`, `REPORT.md`, and provenance
without refitting, reusing the saved 36-row `n_boot=1000` main bootstrap table
(`bootstrap_reused_from_saved=true` in `v4_results.json`). v4 features use
raw calibrated pixel flux for
cross-band SED ratios and are not invariant to per-band scaling; shape,
arc, azimuthal, and scale-texture features are affine-calibration invariant.
v4 feature design was informed by the v3 retrieval audit, so these results are
post-hoc and target-informed.

v4 follow-ups (all use the frozen splits; target-test comparisons are
exploratory/post-hoc):

```powershell
# Source-only feature ensemble and reliability-gated CNN rank fusion
python scripts/ensemble_reliability_v4.py --n-boot 1000
# Complete-only vs combined masked-band benchmark across all 199,996 objects
python scripts/train_lens_v4_incomplete.py --n-boot 1000
# Small-scope masked-band self-supervised CNN pilot (GPU recommended)
python scripts/self_supervised_pilot_v4.py
# Calibration-free physical lens-model verifier extraction and pilot
python scripts/extract_lens_verifier_v4.py --workers 4
python scripts/train_lens_verifier_v4.py --n-boot 1000 --workers 4
```

The ensemble script reads saved five-seed v4 predictions and three-seed
dihedral-TTA CNN predictions and writes under
`reports/lens_physics_v4/ensemble/`. The masked-band benchmark reads the
complete and incomplete v4 feature tables plus `splits_v3_all.json` and writes
under `reports/lens_physics_v4/incomplete/` and
`experiments/lens_v4_incomplete/`. The SSL pilot is a deliberately small
one-seed subset pilot (not full 199,996-object pretraining) and writes under
`reports/self_supervised_v4/`. The verifier extraction reads
`images_v3.h5` and writes provenance to
`reports/lens_physics_v4/verifier_feature_provenance.json`; the training pilot
evaluates standalone, appended, and source-validation-selected rank-fusion
variants under `reports/lens_physics_v4/verifier_pilot/`. Verifier features
and thresholds were informed by v3 retrieval failure modes and a prototype,
so all verifier target-test results are post-hoc/target-informed and
exploratory.

## 5. Fusion, adaptation, interventions, feature-set challengers, leakage, and definitive table

```powershell
python scripts/ensemble_lens_cnn_v3.py --n-boot 1000
python scripts/assemble_definitive_results_v3.py
python scripts/adapt_cnn_v3.py --n-boot 1000
python scripts/run_image_interventions_v3.py --n-boot 1000
python scripts/run_psf_matching_v3.py --n-boot 1000
python scripts/run_morphology_interventions_v3.py --n-boot 1000
python scripts/target_normalization_v3.py --n-boot 1000
python scripts/shift_aware_fusion_v3.py --n-boot 1000
python scripts/train_lens_extended_v3.py --n-boot 1000
python scripts/train_lens_svm_v3.py --n-boot 500
python scripts/train_lens_dr_v3.py --n-boot 500
python scripts/leakage_sensitivity_v3.py --n-boot 500
```

`ensemble_lens_cnn_v3.py` reads the saved seed-42 CNN and `lens_115` HistGB
test predictions from steps 3 and 4 and writes
`reports/lens_physics_v3/ensemble/ensemble_summary.csv` and
`ensemble_weight_sweep.csv` for the README figure and the definitive table.
`assemble_definitive_results_v3.py` reads those ensemble outputs plus
`multiseed/multiseed_auc_summary.csv` from step 4 and
`reports/cnn_v3/cnn_v3_results.json` from step 3, so run it after
`ensemble_lens_cnn_v3.py`.
`adapt_cnn_v3.py` uses the seed-42 CNN checkpoint from step 3.
`run_image_interventions_v3.py`, `run_psf_matching_v3.py`, and
`run_morphology_interventions_v3.py` load the saved seed-42 `lens_115` HistGB
models from step 4. `train_lens_dr_v3.py` uses the domain-randomised features
from step 2; `leakage_sensitivity_v3.py` uses
`reports/splits_v3/duplicate_groups.csv` from step 1. `shift_aware_fusion_v3.py`
uses the saved seed-42 feature and CNN test predictions.

## 6. CNN dihedral TTA and combined pipeline

`evaluate_cnn_tta_v3.py` evaluates one CNN seed per call. Run the seed-42
summary at the report root and write the per-seed directories expected by the
combined pipeline:

```powershell
python scripts/evaluate_cnn_tta_v3.py --n-boot 1000
python scripts/evaluate_cnn_tta_v3.py --seed 42 --out-dir reports/lens_physics_v3/cnn_tta/seed_42 --n-boot 1000
python scripts/evaluate_cnn_tta_v3.py --seed 101 --out-dir reports/lens_physics_v3/cnn_tta/seed_101 --n-boot 1000
python scripts/evaluate_cnn_tta_v3.py --seed 202 --out-dir reports/lens_physics_v3/cnn_tta/seed_202 --n-boot 1000
python scripts/combined_pipeline_v3.py --cnn-seeds 42 101 202 --n-boot 1000
```

The combined pipeline averages TTA probabilities over the three CNN seeds and
uses the saved seed-42 `lens_115` HistGB member, so it requires steps 3, 4, and
the per-seed TTA directories above.

Retrieval-oriented audit of saved predictions (no retraining):
`scripts/retrieval_failure_audit_v3.py` reads the saved HistGB test predictions
from step 4, the three-seed TTA predictions from step 6, the frozen complete
feature table, and `images_v3.h5` for contact sheets:

```powershell
python scripts/retrieval_failure_audit_v3.py --n-boot 1000
```

It writes retrieval summaries, paired stratified-bootstrap deltas, threshold
transfer, failure-taxonomy bins, error-group medians, contact sheets, and
`REPORT.md` under `reports/retrieval_audit_v3/`. The script is deterministic for
a given frozen feature table and saved predictions (seed 42, `n_boot=1000`).

## 7. README table/figure and example submission writer

```powershell
python scripts/reproduce_main_table.py --check
python scripts/make_readme_figure.py
python scripts/write_submission_v3.py --predictions experiments/lens_v3/MIXED/lens_115/hist_gb/test_predictions.parquet --out submissions/submission.csv
```

`reproduce_main_table.py` reads only saved summary CSVs under `reports/`
(`lens_physics_v3/multiseed/multiseed_auc_summary.csv`,
`cnn_v3_multiseed/multiseed_cnn_summary.csv`,
`lens_physics_v3/ensemble/ensemble_summary.csv`, and
`lens_physics_v3/combined_pipeline/combined_summary.csv`) and prints/verifies
the six-row README table. `make_readme_figure.py` reads the same summary
tables (plus `multiseed_runs.csv` and `multiseed_cnn_per_seed.csv`) and writes
`reports/figures/readme_main_results.png`; neither needs challenge data. Heavy
predictions and checkpoints are untracked; see [`RELEASES.md`](RELEASES.md)
for packaging/fetching them. The submission writer example writes a
schema-agnostic CSV; the official challenge submission schema was not
available in the published material, so check its flags before a real
submission.

## Notes on result scope

- Feature-model main results and `multiseed_auc_summary.csv` use five seeds
  (42, 101, 202, 303, 404).
- Plain CNN and TTA results use three seeds (42, 101, 202). Fixed-weight fusion,
  shift-aware fusion, operational evaluation, the style decomposition, and the
  feature member of the combined pipeline use seed-42 feature predictions;
  paired feature-versus-CNN recomputations therefore use seed-42 feature
  predictions (see
  [`reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv`](../reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv)).
- Post-hoc, target-test-informed choices are disclosed in
  [`reports/MODEL_SELECTION_2026-12-24.md`](../reports/MODEL_SELECTION_2026-12-24.md).
  No tested method closes the cross-pipeline gap; see
  [`reports/EVIDENCE_SYNTHESIS.md`](../reports/EVIDENCE_SYNTHESIS.md).
