# CURRENT STATUS

**Last updated:** 2026-12-17  
**Current phase:** Phase 7 Complete (Feature-Group Ablation on `raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main`

## Completed
- Phase 1–2: Dataset audit, `manifest_v2.parquet`, `splits_v2.json`, and EDA.
- Phase 4: Classical ML & 5-Band CNN baselines.
- Phase 6: Domain-shift diagnostics ([`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v2/DOMAIN_SHIFT_REPORT.md)).
- Phase 7: Feature-group ablation ([`FEATURE_ABLATION_REPORT.md`](reports/feature_ablation_v2/FEATURE_ABLATION_REPORT.md)).
- Full `pytest` suite (`25 passed in 27.52s`).

## Next three priorities
1. Phase 8: Controlled image-level interventions (background/noise/intensity matching).
2. Phase 9: Domain-generalization / normalization mitigations on `splits_v2.json`.
3. Phase 10: Final model selection & challenge submission preparation.
