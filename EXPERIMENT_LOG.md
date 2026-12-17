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

# Entry: PHASE9-TRANSFORMATION-IMPACT-V2 — Transformation Impact & Paired Bootstrap (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  
- **Command:** `python scripts\run_transformation_impact_v2.py` (`n_boot=2000`)
- **Results:** `background_subtraction_plus_noise_normalization` causes statistically significant asymmetric transfer changes: `D1_TO_D2` `-0.0676` (`-0.1226` to `-0.0115`), `D2_TO_D1` `+0.0568` (`+0.0158` to `+0.1018`), `MIXED` `-0.0101` (not significant).
- **Artifacts:** `experiments/transformation_impact_v2/`, `reports/transformation_impact_v2/TRANSFORMATION_IMPACT_REPORT.md`.
