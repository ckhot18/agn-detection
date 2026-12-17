# Experiment & Milestone Log

---

# Entry: PHASE2-EDA-V2-001 — Master Manifest, Fixed Splits & Phase 2 EDA (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: BASE-V2-CLASSICAL-001 — E1 Feature Extraction & Classical ML Baselines (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: CNN-V2-001 — Five-Band CNN Baseline (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE6-DOMAIN-SHIFT-V2 — Pipeline Classifier & Feature-Group Diagnostics (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE7-FEATURE-ABLATION-V2 — Feature-Group Ablation (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  
- **Command:** `python scripts\run_feature_ablation_v2.py`
- **Results (val-selected best ROC-AUC):** `MIXED` best `without_spatial_peaks` (`0.9251`), `D1_TO_D2` best `all_features` (`0.7017`), `D2_TO_D1` best `only_background_noise` (`0.7109`).
- **Artifacts:** `experiments/feature_ablation_v2/`, `reports/feature_ablation_v2/FEATURE_ABLATION_REPORT.md`.
