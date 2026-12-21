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

## 2026-12-20 — `raw_v3` Splits (`splits_v3.json`)
- **Command:** `python -m scripts.create_splits_v3` (seed `42`, `is_complete_5band == True` -> `119,049` objects)
- **Output:** `data/interim_v3/splits_v3.json`
- **Counts:**
  - `MIXED`: `83,333` train / `17,857` val / `17,859` test
  - `D1_TO_D2`: `41,796` train (`D1`) / `8,956` val (`D1`) / `8,902` test (`D2`)
  - `D2_TO_D1`: `41,537` train (`D2`) / `8,901` val (`D2`) / `8,957` test (`D1`)
- **Tests:** `python -m pytest` — `42 passed in 211.43s`.

## 2026-12-20 — `raw_v3` Classical ML & CNN Baselines (`seed=42`)
- **E1 Features:** `python -m scripts.extract_e1_features_v3` (`524.79s`, `119,049` objects -> `data/processed_v3/e1_features_v3.parquet`)
- **Classical ML:** `python -m scripts.train_baselines_v3` (`7m37s`, `reports/baseline_v3/baseline_v3_summary.csv`)
- **CNN (`baseline`, `cnn4`, `seed=42`):** `python -m scripts.train_cnn_v3 --configs baseline cnn4 --seeds 42` (`4h58m55s`, `reports/cnn_v3/cnn_v3_summary.csv`)

## 2026-12-21 — `raw_v3` Domain-Shift Diagnostics (`run_domain_shift_v3.py`)
- **Command:** `python -m scripts.run_domain_shift_v3` (`13m15s`)
- **Exp 1 (E1 Pipeline Classifier):** `0.9600` overall, `0.9731` lens-only, `0.9661` non-lens-only
- **Exp 5 (CNN-4 Embedding Domain Classifier):** `0.9993` overall, `0.9998` lens-only, `0.9993` non-lens-only
- **Report:** `reports/domain_shift_v3/DOMAIN_SHIFT_REPORT.md`
