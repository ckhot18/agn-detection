# CURRENT STATUS

**Last updated:** 2026-12-17  
**Current phase:** Phase 4 Complete (Classical ML + 5-Band CNN Baselines on `raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main`

## Overall state
Both classical ML baselines (Dummy, Logistic Regression, Extra Trees, HistGradientBoosting) and the 5-band CNN baseline (`FiveBandCNN`) are complete and evaluated on `raw_v2` using the exact same `splits_v2.json` partitions. All 21 unit/integration tests pass.

## Completed
- Phase 1 dataset audit ([`INITIAL_DATASET_AUDIT.md`](reports/dataset_audit/INITIAL_DATASET_AUDIT.md)).
- Phase 2 manifest (`manifest_v2.parquet`), fixed splits (`splits_v2.json`), and EDA ([`PHASE_2_EDA_REPORT.md`](reports/eda_v2/PHASE_2_EDA_REPORT.md)).
- Phase 4 Classical Baselines ([`BASELINE_REPORT.md`](reports/baseline_v2/BASELINE_REPORT.md)).
- Phase 4 5-Band CNN Baseline ([`CNN_BASELINE_REPORT.md`](reports/cnn_v2/CNN_BASELINE_REPORT.md)).
- Full `pytest` suite (`21 passed in 28.12s`).

## Next three priorities
1. Phase 6: Train a `D1` vs `D2` pipeline classifier on the 56 E1 features to quantify domain separability.
2. Phase 6–7: Compute permutation importance and run feature-group ablations (background/noise vs brightness/SNR vs shape/peaks) to explain why `LogisticRegression` transfers best (`0.727` / `0.705` AUC) while `FiveBandCNN` (`0.634` / `0.456`) and tree models degrade.
3. Phase 8–9: Test physically motivated normalization/mitigation hypotheses on the fixed splits.
