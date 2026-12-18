# CURRENT STATUS

**Last updated:** 2026-12-18  
**Current phase:** Phase 11 Complete (5-Band CNN Development on `raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main`

## Completed
- Phase 1–2: Dataset audit, `manifest_v2.parquet`, `splits_v2.json`, and EDA.
- Phase 4: Classical ML & initial 5-Band CNN baselines.
- Phase 6–10: Domain-shift diagnostics, feature-group ablation, image interventions, paired bootstrap, and CORAL.
- Phase 11: Compact 5-Band CNN with dihedral augmentation + `arcsinh` compression (`CNN-4` achieves `0.9601 ± 0.0042` `MIXED` AUC, `0.6930 ± 0.0145` `D1_TO_D2`, `0.5003 ± 0.0321` `D2_TO_D1`; frozen-embedding domain AUC `0.9870`).
- Full `pytest` suite (`30 passed in 15.47s`).
