# Experiment & Milestone Log

---

# Entry: PHASE2-EDA-V2-001 — Master Manifest, Fixed Splits & Phase 2 EDA (`raw_v2`)

**Date/time:** 2026-12-17 | **Status:** Completed  
- `4,000` unique objects (`1,000` each in `D1_L`, `D1_N`, `D2_L`, `D2_N`), 100% complete across `g, r, i, z, y`.

---

# Entry: BASE-V2-CLASSICAL-001 — E1 Feature Extraction & Classical ML Baselines (`raw_v2`)

**Date/time:** 2026-12-17 | **Status:** Completed  
- `MIXED`: HistGradientBoosting (`0.923` AUC), Extra Trees (`0.922` AUC), Logistic Regression (`0.890` AUC).
- Cross-pipeline: Logistic Regression transfers best (`0.727` `D1_TO_D2`, `0.705` `D2_TO_D1`).

---

# Entry: CNN-V2-001 — Five-Band CNN Baseline (`raw_v2`)

**Date/time:** 2026-12-17 | **Hardware:** NVIDIA GeForce RTX 2050 (4 GB) | **Status:** Completed  
- **Command:** `python scripts\train_cnn_v2.py` (`2m 55s`, `seed=42`, train-only channel standardization)
- **Results (ROC-AUC):** `MIXED` `0.867` (`MIXED_D1` `0.910`, `MIXED_D2` `0.819`), `D1_TO_D2` `0.634`, `D2_TO_D1` `0.456`.
- **Artifacts:** `experiments/cnn_v2/{MIXED,D1_TO_D2,D2_TO_D1}/`, `reports/cnn_v2/CNN_BASELINE_REPORT.md`, `reports/cnn_v2/cnn_vs_classical_comparison.csv`.
