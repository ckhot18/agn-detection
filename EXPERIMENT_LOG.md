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

# Entry: PHASE10-CORAL-V2 — CORAL Feature-Level Domain Adaptation (`raw_v2`)
**Date/time:** 2026-12-18 | **Status:** Completed  
- **Command:** `python scripts\run_coral_v2.py` (`n_boot=2000`)
- **Results:** CORAL reduces covariance Frobenius norm (`24.17->0.20` `D1_TO_D2`, `7733.58->9.79` `D2_TO_D1`), but does not improve lens detection (`D1_TO_D2` `-0.0101` ns, `D2_TO_D1` `-0.0605` sig).
- **Artifacts:** `src/lensed_agn/coral.py`, `experiments/coral_v2/coral_results.json`, `reports/coral_v2/CORAL_REPORT.md`.
