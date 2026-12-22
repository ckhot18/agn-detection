# Protocol Audit: `raw_v3` Physics-Informed Experiments

**Purpose:** a checklist-level audit of the evaluation protocol behind the
`lens_115` results, with programmatic checks where possible.  **Date:** 2026-12-23.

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

The only place where a reported curve uses test labels to choose something is
the fusion weight sweep, which is explicitly a diagnostic of how the trade-off
behaves; the deployed fusion weight is fixed at 0.5 and the conservative
worst-case analysis is reported as analysis, not model selection.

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
- **CNN:** single seed (42); preprocessing statistics from the training split;
  checkpoint selected by validation AUC; threshold from validation.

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
- CNN results are single-seed; only feature models have seed-level uncertainty.
- No external validation set (official challenge test, third simulator, or real
  data) exists in the repository.

## 6. Reproduce

```powershell
python -m scripts.create_splits_v3          # frozen splits (already committed inputs)
python scripts/create_splits_all_v3.py
python scripts/extract_lens_features_v3.py
python scripts/train_lens_models_v3.py --n-boot 1000
python scripts/train_lens_multiseed_v3.py --seeds 42 101 202 303 404 --n-boot 1000
python scripts/assemble_definitive_results_v3.py
```
