# Protocol Audit: `raw_v3` Physics-Informed Experiments

**Purpose:** a checklist-level audit of the evaluation protocol behind the
`lens_115` results, with programmatic checks where possible.  **Date:** 2026-12-23
(disclosure and seed-scope notes added 2026-12-24).

## 1. Data and splits

| Check | Result |
|---|---|
| Complete objects in `splits_v3.json` | 119,049 |
| All objects in `splits_v3_all.json` | 199,996 |
| Train/val/test overlap within each setting | 0 for all three settings (complete) and all three (all-object) |
| Splits are object-level (all bands together) | Yes: one row per `object_id`, split lists contain IDs |
| Class balance per split | lens fraction 0.4996–0.5016 in every split |
| Pipeline composition | `MIXED` mixes D1/D2; `D1_TO_D2` trains/validates on D1 and tests on D2; `D2_TO_D1` the reverse |
| Complete split IDs preserved in the all-object split | True for train/val/test in every setting |

Splits are frozen JSON files and are never regenerated inside an experiment.

## 2. Where each step is fitted (no target labels)

| Step | Fitted on | Uses target labels? | Uses test data? |
|---|---|---|---|
| StandardScaler (LogReg) | Training split (inside the sklearn pipeline) | No (unsupervised) | No |
| Missing-band imputation (complete-only variant) | Training-split medians | No | No |
| Model hyperparameters | Fixed from the `raw_v2` baselines (`make_model` defaults); no search | n/a | No |
| F1 decision threshold | Source validation split | Yes (validation only) | No |
| Feature-group definitions | Defined by physics, before evaluation | No | No |
| Robust feature selection (`select_robust_features_v3.py`) | `MIXED` training rows only | Yes (training labels) | No |
| Bootstrap CIs and paired deltas | Test split | Yes, for uncertainty only | Yes (evaluation) |
| Fusion weight sweep | Test split | Yes | Yes: **diagnostic only**, not a selection rule |
| Target-side normalisation (`target_normalization_v3.py`) | Unlabeled target test features | No | Yes (transductive diagnostic) |
| AdaBN adaptation (`adapt_cnn_v3.py`) | Unlabeled target test images (BN stats) | No | Yes (transductive diagnostic) |
| Dihedral TTA (`evaluate_cnn_tta_v3.py`) | No fitting (test-time augmentation) | No | Yes (evaluation) |
| Combined-pipeline fusion/moment matching | Test predictions; moment match uses target features | Only for evaluation | Yes (exploratory composition) |

The primary benchmark has no target-label fitting; the only test-label use in
the 2026-12-23 audit was the fusion weight sweep, explicitly a diagnostic. The
deployed weight there was fixed at 0.5 and the worst-case analysis was reported
as analysis, not model selection. A later 2026-12-24 review found additional
follow-up choices informed by target-test scores across feature-set preference,
fusion rules, moment matching, TTA, and the combined pipeline. They are
disclosed in [`../MODEL_SELECTION_2026-12-24.md`](../MODEL_SELECTION_2026-12-24.md)
and the consistency audit in
[`../AUDIT_INCONSISTENCIES_2026-12-24.md`](../AUDIT_INCONSISTENCIES_2026-12-24.md).
Transductive transforms/AdaBN use unlabeled target data and are labeled as
diagnostics, not part of the default source-only protocol.

## 3. Evaluation protocol

- **Ranking metrics:** ROC-AUC, average precision, recall at 1% and 0.1% FPR,
  precision at 90% recall, from `lensed_agn.lens_evaluation`.
- **Uncertainty:** stratified bootstrap (pipeline × class strata) with 1,000
  resamples; paired bootstrap for model comparisons on the same objects.
- **Threshold metrics:** threshold chosen on validation by maximum F1, then
  applied unchanged to test; balanced accuracy/F1/precision/recall reported.
- **Calibration:** Brier, log loss, 10-bin ECE, plus calibration slope and
  intercept estimated on the evaluation data as diagnostics.
- **Seed robustness:** HistGB retrained with seeds 42/101/202/303/404; mean, SD,
  and 95% t-intervals reported for the four feature sets.
- **CNN:** plain CNN and dihedral TTA evaluated on three seeds (42/101/202;
  three-seed means ± SD); combined pipeline uses the 3-seed TTA ensemble.
  Preprocessing statistics from the training split; checkpoint selected by
  validation AUC; threshold from validation. Fixed/shift-aware fusion,
  operational evaluation, and style decomposition remain seed-42 predictions.

## 4. Guardrails

- Pipeline identity, object IDs, filenames, and metadata are never model
  inputs; pipeline identity is used only for stratification and breakdowns.
- All bands of an object always stay together in every resample.
- Pixel values are uncalibrated, so brightness/colour features are described as
  relative and no physical magnitudes are claimed.

## 5. Known limits of this audit

- Multiple comparisons across ~60 model/setting cells are not corrected; the
  reported intervals are per-comparison.
- Bootstrap intervals for different models share the same test objects, so they
  are not independent.
- Hyperparameters were fixed rather than tuned, which protects against test
  leakage but may leave performance on the table.
- Plain/TTA CNN results have three-seed uncertainty; seed-42-only fusion,
  operational, style, and combined-feature-member conclusions still inherit
  single-seed uncertainty. Paired feature-vs-CNN recomputations use seed-42
  feature predictions because no per-seed feature test predictions were saved
  (`analysis/cnn_multiseed_paired_deltas.csv`).
- Target-test-informed post-hoc choices exist in follow-up experiments and are
  disclosed in `MODEL_SELECTION_2026-12-24.md`; they are not pre-registered.
- No external validation set (official challenge test, third simulator, or real
  data) exists in the repository.

## 6. Reproduce

See [`docs/REPRODUCE.md`](../../docs/REPRODUCE.md) for the full ordered command
list (environment, dataset audit, manifest/HDF5 conversion, frozen splits,
feature extraction, CNN seeds, feature benchmark, ensemble/fusion, and README
figure). In particular, `assemble_definitive_results_v3.py` must run after the
scripts that produce its saved inputs: `train_cnn_v3.py` (and
`aggregate_cnn_multiseed_v3.py`), `train_lens_models_v3.py`,
`train_lens_multiseed_v3.py`, and `ensemble_lens_cnn_v3.py`.
