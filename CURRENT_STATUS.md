# CURRENT STATUS

**Last updated:** 2026-12-18  
**Current phase:** Phase 10 Complete (CORAL Feature-Level Domain Adaptation on `raw_v2`)  
**Latest dataset version:** `raw_v2` (`data/raw_v2/small_dataset`, 4,000 objects / 20,000 FITS files)  
**Current Git branch:** `main`

## Completed
- Phase 1–2: Dataset audit, `manifest_v2.parquet`, `splits_v2.json`, and EDA.
- Phase 4: Classical ML & 5-Band CNN baselines.
- Phase 6: Domain-shift diagnostics ([`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v2/DOMAIN_SHIFT_REPORT.md)).
- Phase 7: Feature-group ablation ([`FEATURE_ABLATION_REPORT.md`](reports/feature_ablation_v2/FEATURE_ABLATION_REPORT.md)).
- Phase 8: Controlled image-level interventions ([`IMAGE_INTERVENTION_REPORT.md`](reports/image_interventions_v2/IMAGE_INTERVENTION_REPORT.md)).
- Phase 9: Transformation impact & paired bootstrap ([`TRANSFORMATION_IMPACT_REPORT.md`](reports/transformation_impact_v2/TRANSFORMATION_IMPACT_REPORT.md)).
- Phase 10: CORAL feature-level domain adaptation ([`CORAL_REPORT.md`](reports/coral_v2/CORAL_REPORT.md)).
- Full `pytest` suite (`28 passed in 37.83s`).
