# CURRENT STATUS

**Last updated:** 2026-12-20  
**Current phase:** `raw_v3` Domain-Shift Diagnostics Complete (E1 Pipeline AUC `0.9600`; CNN-4 Embedding AUC `0.9993`)  
**Latest dataset version:** `raw_v3` (`data/raw/all_data`, `901,298` FITS files / `199,996` objects / `119,049` complete 5-band objects)  
**Current Git branch:** `main`

## Completed
- Phases 1–10: Dataset audit, manifest/splits/EDA, classical baselines, domain-shift diagnostics, feature-group ablation, image interventions, paired bootstrap, and CORAL.
- Phase 11: Improved 5-Band CNN (`CNN-4`: `0.9601 ± 0.0042` `MIXED` AUC).
- Phase 11D: Domain-Adversarial 5-Band CNN (`DANN`, $\lambda_{\text{grl}}=0.25$): improves `D2_TO_D1` (`0.5003 -> 0.5849`, significant in 2/3 seeds) while preserving `D1_TO_D2` (`0.6934`).
- Full `pytest` suite (`32 passed in 28.82s`).
