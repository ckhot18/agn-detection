# CURRENT STATUS

**Last updated:** 2026-12-17  
**Current phase:** Phase 4 Classical ML Baselines Complete (`raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main` (uncommitted Phase 1, 2, and 4-classical deliverables ready for review)

## Overall state
Stage A (56 E1 feature extraction), Stage B (Dummy, Logistic Regression, Extra Trees, HistGradientBoosting), and Stage C (evaluation with 1,000-resample stratified bootstrap CIs) are complete and reproducible on `raw_v2`. All 19 unit/integration tests pass.

## Completed
- Phase 1 dataset audit ([`INITIAL_DATASET_AUDIT.md`](reports/dataset_audit/INITIAL_DATASET_AUDIT.md)).
- Phase 2 manifest (`manifest_v2.parquet`), fixed splits (`splits_v2.json`), and EDA ([`PHASE_2_EDA_REPORT.md`](reports/eda_v2/PHASE_2_EDA_REPORT.md)).
- Phase 4 Stage A: Extracted & validated 56 E1 features (`data/processed_v2/e1_features_v2.parquet`, `4,000` rows, determinism verified).
- Phase 4 Stages B & C: Evaluated 4 classical baselines across `MIXED` (`MIXED_D1`, `MIXED_D2`), `D1_TO_D2`, and `D2_TO_D1` ([`BASELINE_REPORT.md`](reports/baseline_v2/BASELINE_REPORT.md)).
- Unit tests in `tests/test_v2_baselines.py` (`19 passed` in `pytest`).

## Latest reliable results (`raw_v2`)
| Setting | Best Model | ROC-AUC (95% CI) | AP (95% CI) |
|---|---|---:|---:|
| `MIXED` | HistGradientBoosting | 0.923 (0.901–0.940) | 0.922 (0.900–0.940) |
| `MIXED_D1` | HistGradientBoosting | 0.950 (0.926–0.968) | 0.947 (0.922–0.968) |
| `MIXED_D2` | Extra Trees | 0.893 (0.854–0.924) | 0.895 (0.852–0.930) |
| `D1_TO_D2` | Logistic Regression | 0.727 (0.669–0.780) | 0.699 (0.632–0.774) |
| `D2_TO_D1` | Logistic Regression | 0.705 (0.645–0.770) | 0.663 (0.601–0.746) |

## Next three priorities
1. Review and commit Phase 1–4 classical baseline deliverables.
2. Implement and evaluate a modest 5-band CNN baseline on the exact same `splits_v2.json` partitions.
3. Run Phase 6 domain-shift diagnostics (pipeline classifier + feature importance / group ablations) to understand the `0.16–0.32` cross-pipeline gap.
