# Reports Index

Scientific reports and machine-readable results for this project. Documents marked *(root)* live directly in `reports/`.

## Cross-cutting documents *(root)*

| Document | Purpose |
|---|---|
| [`CHALLENGE_CONTEXT.md`](CHALLENGE_CONTEXT.md) | Official challenge description, data format, and open questions |
| [`AUDIT_INCONSISTENCIES_2026-12-24.md`](AUDIT_INCONSISTENCIES_2026-12-24.md) | **Dated consistency audit** of claims against saved results (before doc edits) |
| [`MODEL_SELECTION_2026-12-24.md`](MODEL_SELECTION_2026-12-24.md) | **Dated disclosure** of target-test-informed choices and source-only rule for January |
| [`physics_vs_fingerprint/`](physics_vs_fingerprint/) | **New.** Does the model recognise lensing or simulator style? Style-stratified and overlap-matched decomposition of HistGB and CNN predictions |
| [`EVIDENCE_SYNTHESIS.md`](EVIDENCE_SYNTHESIS.md) | All evidence mapped to research questions RQ1-RQ10 (updated 2026-12-24) |
| [`leakage_sensitivity_v3/`](leakage_sensitivity_v3/) | **New.** Near-duplicate grouped sensitivity: bounds the benchmark optimism |
| [`RESEARCH_PLAN_JAN.md`](RESEARCH_PLAN_JAN.md) | Research plan until the January test set (status updated 2026-12-24) |
| [`PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md) | Historical v1 handoff (4,000-object baseline; superseded) |
| [`ELI5_EXPERIMENT_DECISIONS.md`](ELI5_EXPERIMENT_DECISIONS.md) | Plain-language v1 experiment decisions (historical) |
| [`E1_E2_E3_AUDIT.md`](E1_E2_E3_AUDIT.md) | Audit of the v1 E1-E3 experiments (historical) |

## `raw_v3` (current dataset)

| Directory | Contents |
|---|---|
| [`dataset_audit_v3/`](dataset_audit_v3/) | Dataset audit and manifest validation |
| [`baseline_v3/`](baseline_v3/) | Classical baselines (E1 features) |
| [`cnn_v3/`](cnn_v3/) | Five-band CNN baselines |
| [`cnn_v3_multiseed/`](cnn_v3_multiseed/) | **New.** Three-seed CNN evaluation (mean ± SD, seed ensemble) |
| [`domain_shift_v3/`](domain_shift_v3/) | Pipeline separability diagnostics |
| [`phase12_physics_features/`](phase12_physics_features/) | Physics-informed feature provenance |
| [`retrieval_audit_v3/`](retrieval_audit_v3/) | **New.** Retrieval metrics, paired bootstrap deltas, threshold transfer, failure taxonomy, error-group medians, contact sheets |
| [`lens_physics_v4/`](lens_physics_v4/) | **New.** Second-generation v4 physics features (83), five-seed main benchmark, retrieval metrics, paired seed/bootstrap deltas, feature-group ablations, v4 ensemble/fusion, masked-band all-object benchmark, and calibration-free lens-model verifier pilot. Start with [`REPORT.md`](lens_physics_v4/REPORT.md). |
| [`self_supervised_v4/`](self_supervised_v4/) | **New.** Small-scope one-seed masked-band contrastive SSL CNN feasibility pilot (8,000-object subset; complete objects only). |
| [`lens_physics_v3/`](lens_physics_v3/) | **Main study.** Features, ablations, uncertainty, fusion, calibration, selection, AdaBN, interventions, feature evidence, operations. Start with [`LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md). New 2026-12-23 sub-experiments: [`psf_matching/`](lens_physics_v3/psf_matching/), [`morphology_interventions/`](lens_physics_v3/morphology_interventions/), [`target_normalization/`](lens_physics_v3/target_normalization/) (LogReg-only positive; hurts HistGB), [`shift_aware_fusion/`](lens_physics_v3/shift_aware_fusion/), [`extended_features/`](lens_physics_v3/extended_features/), [`cnn_tta/`](lens_physics_v3/cnn_tta/); 2026-12-24: [`svm/`](lens_physics_v3/svm/), [`domain_randomized_features/`](lens_physics_v3/domain_randomized_features/), [`combined_pipeline/`](lens_physics_v3/combined_pipeline/). Paired multi-seed CNN recomputations: [`analysis/cnn_multiseed_paired_deltas.csv`](lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv). See also [`PROTOCOL_AUDIT.md`](lens_physics_v3/PROTOCOL_AUDIT.md) and [`EXTERNAL_VALIDATION.md`](lens_physics_v3/EXTERNAL_VALIDATION.md). |

## `raw_v2` (earlier development dataset)

| Directory | Contents |
|---|---|
| [`eda_v2/`](eda_v2/) | Exploratory data analysis |
| [`baseline_v2/`](baseline_v2/) | Classical baselines |
| [`cnn_v2/`](cnn_v2/) | CNN baselines and DANN |
| [`domain_shift_v2/`](domain_shift_v2/) | Domain-shift diagnostics |
| [`feature_ablation_v2/`](feature_ablation_v2/) | Feature-group ablations |
| [`image_interventions_v2/`](image_interventions_v2/) | Image-level interventions |
| [`transformation_impact_v2/`](transformation_impact_v2/) | Paired bootstrap of transformations |
| [`coral_v2/`](coral_v2/) | CORAL domain adaptation |
| [`dann_v2/`](dann_v2/) | Domain-adversarial CNN |

## Supporting material

| Path | Contents |
|---|---|
| [`audits/`](audits/) | Early audits |
| [`figures/`](figures/) | Shared figures |
| [`logs/`](logs/) | Execution logs |
| `dataset_inventory_summary.{json,txt}` | Dataset inventory |
| `e2_experiment.json`, `e2_feature_importance.csv`, `e3_experiment.json` | Early E2/E3 experiment records |
| `environment_check.txt` | Environment snapshot |
| `fits_dimensions_audit.csv`, `fits_header_dump_D1_L00000000.txt` | FITS structure audit |
