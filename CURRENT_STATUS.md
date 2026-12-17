# CURRENT STATUS

**Last updated:** 2026-12-17  
**Current phase:** Phase 6 Complete (Domain-Shift Diagnostics on `raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main`

## Overall state
Phases 1, 2, 4 (Classical ML + 5-Band CNN), and 6 (Domain-Shift Diagnostics) are complete on `raw_v2`. All 24 unit/integration tests pass.

## Completed
- Phase 1 dataset audit ([`INITIAL_DATASET_AUDIT.md`](reports/dataset_audit/INITIAL_DATASET_AUDIT.md)).
- Phase 2 manifest (`manifest_v2.parquet`), fixed splits (`splits_v2.json`), and EDA ([`PHASE_2_EDA_REPORT.md`](reports/eda_v2/PHASE_2_EDA_REPORT.md)).
- Phase 4 Classical Baselines ([`BASELINE_REPORT.md`](reports/baseline_v2/BASELINE_REPORT.md)) & 5-Band CNN Baseline ([`CNN_BASELINE_REPORT.md`](reports/cnn_v2/CNN_BASELINE_REPORT.md)).
- Phase 6 Domain-Shift Diagnostics ([`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v2/DOMAIN_SHIFT_REPORT.md)): `HistGradientBoosting` pipeline classifier achieves `0.9935` test ROC-AUC (`0.9936` lens-only, `0.9946` non-lens-only); `background_noise` (`0.2375` AUC drop) and `brightness_intensity` (`0.0907` AUC drop) dominate pipeline separability.
- Full `pytest` suite (`24 passed in 31.19s`).

## Next three priorities
1. Phase 7: Run feature-group ablation studies on lens detection (`MIXED`, `D1_TO_D2`, `D2_TO_D1`) starting with `background_noise` removal.
2. Phase 8: Test controlled image interventions (background/noise matching) on `raw_v2`.
3. Phase 9: Evaluate domain-generalization / normalization mitigations on the fixed splits.
