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

# Entry: PHASE8-IMAGE-INTERVENTIONS-V2 — Controlled Image-Level Interventions (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  
- **Command:** `python scripts\run_image_interventions_v2.py`
- **Results:** Pipeline AUC drops slightly (`0.9935 -> 0.9750` / `0.9751`). Lens detection shows asymmetric transfer: `background_subtraction_only` (`MIXED` `0.9195`, `D1_TO_D2` `0.6934`, `D2_TO_D1` `0.6424`); `background_subtraction_plus_noise_normalization` (`MIXED` `0.9125`, `D1_TO_D2` `0.6342`, `D2_TO_D1` `0.6742`).
- **Artifacts:** `experiments/image_interventions_v2/`, `reports/image_interventions_v2/IMAGE_INTERVENTION_REPORT.md`.
