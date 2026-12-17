# Experiment & Milestone Log

---

# Entry: PHASE2-EDA-V2-001 — Master Manifest, Fixed Splits & Phase 2 EDA (`raw_v2`)

**Date/time:** 2026-12-17  
**Dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, `4,000` objects, `20,000` FITS files)  
**Environment:** Python 3.12.10, `numpy 2.5.4`, `pandas 3.1.0`, `astropy 8.0.3`, `matplotlib 3.11.2`, `pytest 8.4.2`  
**Status:** Completed

## 1. Objective
Build the validated object-level manifest (`manifest_v2`), deterministic leakage-safe splits (`splits_v2.json`), and descriptive Phase 2 EDA before any feature extraction or model training.

## 2. Commands Run
- `python scripts\build_manifest_v2.py`
- `python scripts\create_splits_v2.py`
- `python scripts\run_eda_v2.py`
- `python -m pytest -q` (`17 passed in 23.08s`)

## 3. Key Observations
- `4,000` unique objects (`1,000` each in `D1_L`, `D1_N`, `D2_L`, `D2_N`), 100% complete across `g, r, i, z, y`.
- `D1` (`SLSim`) has systematically higher `p99` and `max` pixel values than `D2` (`SIMCT`) across all 5 bands, while `p01` (negative noise tail) is closely aligned.

---

# Entry: BASE-V2-CLASSICAL-001 — E1 Feature Extraction & Classical ML Baselines (`raw_v2`)

**Date/time:** 2026-12-17  
**Dataset version:** `raw_v2` (`manifest_v2.parquet`, `splits_v2.json`, `seed=42`)  
**Status:** Completed

## 1. Commands Run
- `python scripts\extract_e1_features_v2.py` (`4,000` rows × `56` features, determinism check `True`)
- `python scripts\train_baselines_v2.py` (`12` model fits across `MIXED`, `D1_TO_D2`, `D2_TO_D1` + `1,000`-resample stratified bootstrap CIs)
- `python -m pytest -q` (`19 passed in 25.19s`)

## 2. Results Summary
- `MIXED`: HistGradientBoosting (`0.923` AUC, `0.922` AP) and Extra Trees (`0.922` AUC, `0.922` AP) outperform Logistic Regression (`0.890` AUC, `0.892` AP).
- Per-pipeline `MIXED`: `MIXED_D1` (`0.935–0.950` AUC) is higher than `MIXED_D2` (`0.834–0.893` AUC) across all models.
- Cross-pipeline: Logistic Regression transfers best in both directions (`0.727` AUC `D1_TO_D2`, `0.705` AUC `D2_TO_D1`), outperforming Extra Trees (`0.678` / `0.600`) and HistGradientBoosting (`0.702` / `0.617`), though a `~0.16–0.32` AUC drop remains.

## 3. Artifacts Created
- `data/processed_v2/e1_features_v2.parquet` & `.csv` (gitignored)
- `models/baseline_v2/*.joblib` (gitignored)
- `experiments/baseline_v2/{MIXED,D1_TO_D2,D2_TO_D1}/{dummy,logreg,extra_trees,hist_gb}/{config.json,metrics.json,predictions.csv}`
- `reports/baseline_v2/BASELINE_REPORT.md`, `baseline_metrics_table.csv`, `baseline_metrics_summary.json`, `figures/*.png`
