# Inconsistency Audit — 2026-12-24

**Scope:** `README.md`, `reports/EVIDENCE_SYNTHESIS.md`, research/status docs, and the result reports cited by them, checked against saved CSV/JSON/Parquet artifacts. This list was written before editing those documents.

**Verification performed:**
- `python -m pytest -q` → `259 passed, 2 warnings` (README test count is correct).
- Recomputed paired stratified bootstrap AUC deltas from saved test predictions (`n_boot=1000`, `seed=42`, strata `pipeline_code_class_code`, helper `lensed_agn.lens_evaluation.paired_stratified_bootstrap_delta`) and saved them to `reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv`.
- Feature predictions are only saved for seed 42; there are no saved per-seed feature test predictions. Five-seed feature results are therefore unpaired descriptive means from `multiseed/multiseed_auc_summary.csv`. Paired comparisons below are explicitly seed-42 feature predictions vs. CNN predictions.

## Recomputed paired AUC deltas (feature − CNN)

| Setting | seed-42 feature − seed-42 CNN | seed-42 feature − plain 3-seed CNN mean | seed-42 feature − seed-42 TTA | seed-42 feature − 3-seed TTA ensemble |
|---|---|---|---|---|
| MIXED | −0.00573 (−0.00707, −0.00438) | −0.00947 (−0.01069, −0.00823) | −0.00755 (−0.00883, −0.00623) | −0.01009 (−0.01133, −0.00887) |
| D1_TO_D2 | +0.03424 (+0.02362, +0.04557) | +0.06302 (+0.05183, +0.07410) | +0.02820 (+0.01807, +0.03913) | +0.06013 (+0.04928, +0.07128) |
| D2_TO_D1 | +0.30216 (+0.29018, +0.31494) | +0.32554 (+0.31355, +0.33832) | +0.30697 (+0.29485, +0.32019) | +0.32556 (+0.31350, +0.33851) |

All 95% intervals above exclude zero (fraction positive is 0.000 in MIXED and 1.000 in both shift directions). The seed-42 comparison reproduces `reports/lens_physics_v3/analysis/cnn_paired_deltas.csv`.

## Inconsistencies and required fixes

### `README.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 34 | E1 row shows `0.6384` / `0.6550` (seed-42 D1/D2) without label; mixed with 5-seed SDs in other rows | `multiseed/multiseed_auc_summary.csv`: E1 5-seed means `0.9558 ± 0.0002`, `0.6393 ± 0.0014`, `0.6722 ± 0.0102` | Use 5-seed mean ± SD for all feature rows; label table conventions |
| 35 | `lens_115` shows `0.7446` (seed-42) but `0.9807 ± 0.0002` / `0.8946 ± 0.0017` (5-seed means/SDs) | `multiseed_auc_summary.csv`: `0.9807 ± 0.0002`, `0.7420 ± 0.0060`, `0.8965 ± 0.0017` | Replace D1 with 5-seed mean ± SD; mark D2 best |
| 36 | `lens_physics_core` row is single-seed `0.9794` / `0.7627` / `0.8782`, and `0.7627` is bolded | `multiseed_auc_summary.csv`: `0.9794 ± 0.0001`, `0.7620 ± 0.0021`, `0.8799 ± 0.0038` | Use 5-seed mean ± SD; bold `0.7620` as best D1_TO_D2 |
| 38 | Fusion row says `(seed 42)` but does not label the feature member/weight; bolded `0.7583` is below 5-seed physics core `0.7620` | `ensemble/ensemble_summary.csv`: fixed 0.5 seed-42 fusion `0.9902 / 0.7583 / 0.8049`; `combined_summary.csv`: 3-seed TTA + agreement fusion `0.9918 / 0.7347 / 0.8085`; `multiseed_auc_summary.csv` | Label seed-42 fixed-weight fusion explicitly; add combined-pipeline row and bold per column correctly |
| 42 | Deltas `+0.106` / `+0.240` are seed-42 paired values | `multiseed/multiseed_delta_summary.csv`: five-seed mean ± SD `+0.0248 ± 0.0004` MIXED, `+0.1028 ± 0.0060` D1, `+0.2243 ± 0.0095` D2 (5/5 positive) | Replace with five-seed mean ± SD; state 5/5 seeds positive |
| 45 | Says CORAL, DANN, AdaBN, calibration, stability selection "all fail to improve cross-pipeline performance" | `dann_v2` report/README: small positive D2_TO_D1 (0.5003→0.5849); `robust_selection`: k=20 D1 `0.7493` vs full `0.7446`; `target_norm` LogReg +0.0092/+0.0196; `combined_pipeline`: no gap closure | Reword to "none closes the gap; some give small/partial gains" and name exceptions |
| 49 | "Target moment matching is the only adaptation positive in both transfer directions" without noting HistGB; "five additional invariant features and dihedral CNN TTA are neutral-to-mixed" | `target_normalization/REPORT.md` (LogReg only); `combined_pipeline/REPORT.md`: HistGB moment matching `-0.116` / `-0.140`; `cnn_tta/REPORT.md`: per-seed TTA positive MIXED/D1, mixed D2; ensemble `0.9907/0.6844/0.5691` | Scope moment matching to LogReg and state tree harm; describe TTA gains accurately |
| 51 | "under shift the plain feature model remains the best (0.7446 / 0.8946)" | `multiseed_auc_summary.csv`: D1 physics core `0.7620 ± 0.0021` > `lens_115` `0.7420 ± 0.0060`; D2 `lens_115` `0.8965 ± 0.0017` > core; `combined_summary.csv` no fusion beats feature under shift | Correct wording: best model is direction-dependent; fusion/combined no shift gain |
| 59 (Doc table) / 61 | Documentation table omits new dated audit/selection docs; test count 259 is correct | New files; test run 259 passed | Add rows for `AUDIT_INCONSISTENCIES_2026-12-24.md` and `MODEL_SELECTION_2026-12-24.md`; keep 259 |
| 83–106 | Reproduce block omits result-producing scripts: `train_lens_svm_v3.py`, `extract_lens_features_dr_v3.py`, `train_lens_dr_v3.py`, `leakage_sensitivity_v3.py`, `combined_pipeline_v3.py` (also `analyze_lens_v3.py`, feature-extraction prerequisites) | `scripts/` listing and experiment log | Add missing commands and required extraction/analysis steps |
| 128 | "All preprocessing, imputation, thresholds, and feature selection are fitted on training or validation data only" | Transductive adaptation diagnostics use unlabeled target test features/images: `target_normalization_v3.py`, `adapt_cnn_v3.py`, `evaluate_cnn_tta_v3.py`; post-hoc method choices used target-test scores | Split claim: primary benchmark fitted on train/val; explicitly label transductive label-free diagnostics; link protocol addendum and selection disclosure |
| 132 | "TTA and fusion results remain seed 42" | TTA run for seeds 42/101/202 (`cnn_tta/REPORT.md`); combined pipeline uses 3-seed TTA ensemble; fixed/shift-aware fusion, operational analysis and combined feature member use seed-42 predictions | Update seed-scope statement precisely |

### `reports/EVIDENCE_SYNTHESIS.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 3 | Date only 2026-12-23 | Updated evidence | Add revision date 2026-12-24 |
| 13–19 | Evidence base omits newer reports and dated selection/audit docs | `reports/` tree | Add entries/links |
| 61–68 | RQ3 table uses seed-42 CNN `0.9864 / 0.7103 / 0.5925` and unlabeled seed-42 feature values | `multiseed_cnn_summary.csv`: `0.9879 ± 0.0013 / 0.6659 ± 0.0440 / 0.5661 ± 0.0264`; `multiseed_auc_summary.csv`: feature 5-seed means | Use 3-seed CNN mean ± SD and 5-seed feature mean ± SD; label seed-42 numbers if mentioned |
| 69–72 | Gap statement built on old values; still directionally right, but needs updated values | Updated table; within-MIXED D1/D2 values from main report are seed-42 | Update wording/values; label seed-42 within-MIXED pair |
| 104–121 | RQ5 table uses single-seed HistGB values without label; line 120 contrasts core/full with seed-42 deltas | `lens_physics_v3_summary.csv` / `LENS_PHYSICS_REPORT` seed-42; `multiseed_auc_summary.csv` for five-seed core/full | Label table as seed-42 main benchmark; state 5-seed core/full comparison separately |
| 130–135 | RQ6 threshold numbers okay; no stale claim | `operational/OPERATIONAL_REPORT.md` | No numeric change; optionally clarify seed-42 benchmark scope |
| 139–154 | RQ7 says interventions remain open and lists only raw_v2/raw_v3 single-property; omits matched-PSF, morphology, and newer evidence | `psf_matching/REPORT.md`; `morphology_interventions/REPORT.md`; `run_image_interventions_v3`; `domain_randomized_features/REPORT.md` | Update status and add PSF/morphology results; remove "interventions remain open" for completed axes |
| 158–172 | RQ8 says "one clear positive" and lacks SVM, shift-aware fusion, moment-matching/HiStGB caveat, TTA multi-seed, DR, leakage sensitivity, extended features, combined pipeline, operational mode | Saved reports/CSVs listed in this audit; `combined_pipeline/REPORT.md` | Rewrite table with all tested methods; "no mitigation closes gap; some give small/model-specific gains" |
| 162 | Physics-feature gain `+0.106 / +0.240` is seed-42 | `multiseed_delta_summary.csv`: `+0.1028 ± 0.0060` / `+0.2243 ± 0.0095` | Use 5-seed mean ± SD |
| 163 | Masked incomplete-object improvement not labeled seed | Experiment log: `--seeds 42` | Label seed-42 result |
| 165 | Fusion row uses seed-42 values as if current | `combined_pipeline/REPORT.md` and `ensemble/` | Label seed-42 fixed fusion; add combined pipeline row |
| 174–192 | RQ9 uses seed-42 CNN values and old paired deltas `+0.034/+0.302`; says fusion improves in MIXED/D1 as general claim; operational numbers unlabeled | `multiseed_cnn_summary.csv`; recomputed CSV; `combined_summary.csv`; `operational_prevalence.csv` | Update to 3-seed means plus recomputed paired comparisons with explicit seed labels; qualify fusion and operational scope |
| 198–214 | RQ10 says TTA/fusion remain seed 42, stale | `cnn_tta/REPORT.md`; `combined_pipeline/REPORT.md`; seed-scoped analyses | State exact seed scope; mark multi-seed re-runs of style/operational/fusion analyses as open/UNVERIFIED |
| 220–230 | Supported/open summary says fixed-weight fusion fails; omits that no mitigation closes gap and newer methods | All reports | Update one-glance summary |
| 232–240 | Open questions stale: Q1 shift-aware fusion now tested; Q2 interventions partially done; Q3 PSF/morphology done | This audit / reports | Replace with current open questions (remaining causal question, masked SSL, multi-seed re-runs, official validation/source-only selection) |

### `docs/CURRENT_STATUS.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 3–5 | Last updated 2026-12-23; headline "target moment matching is the first adaptation that helps both transfer directions" unscoped | `combined_pipeline/REPORT.md` (`-0.116/-0.140` on HistGB) | Update date; scope to LogReg and note HistGB harm; reference selection disclosure |
| 10 | Formatting typo `CORAL.- Phase 11` | File text | Fix punctuation/phase bullet formatting |
| 24 | "no use of held-out target labels in any fitting step" alongside protocol audit; no mention of post-hoc choices/transductive transforms | `target_normalization`/`adabn`/`combined_pipeline`; new selection doc | Qualify: no target labels used to fit primary benchmark; transductive diagnostics and post-hoc choices disclosed |
| 34 | Target moment matching "only adaptation positive in both directions" without LogReg scope | `target_normalization/REPORT.md`; `combined_pipeline/REPORT.md` | Add LogReg-only scope and HistGB `-0.116/-0.140` |
| 37 | TTA results listed as seed-42 `+0.0018 / +0.0060 / -0.0049` | `cnn_tta/REPORT.md`: per-seed and 3-seed ensemble `0.9907/0.6844/0.5691` | Label/update multi-seed TTA result |
| 44 | Combined pipeline summary fine, but doesn't say feature member is seed-42 | `combined_pipeline/REPORT.md` | Add seed scope note if needed |
| 46–52 | Next priorities stale: DR item is done; "carry target moment matching into final pipeline" contradicts HistGB harm; TTA+multi-seed fusion partially done; masked SSL/TENT/FDA still open | Respective reports | Update completed/dropped/open priorities |
| 64 | "CNN results are a single seed (42); feature-model results are five-seed means" | `cnn_v3_multiseed/REPORT.md`; `cnn_tta/REPORT.md` | Update plain CNN 3-seed, TTA 3-seed, seed-scoped fusion/operational/combined feature member |

### `docs/EXPERIMENT_LOG.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 86, 115 | Historical definitive/style entries use seed-42 CNN values; acceptable as date-stamped history but should note scope | `cnn_v3_multiseed/REPORT.md`; `physics_vs_fingerprint/REPORT.md` | Add brief scope note where needed (or final audit entry supersedes) |
| 130–132 | Says tree models invariant to every per-feature monotone transform (used to justify LogReg-only); "first adaptation positive in both transfer directions" unscoped | `combined_pipeline/REPORT.md`: HistGB prediction-time moment matching `-0.116/-0.140`; invariance holds during training, not prediction-time rescaling | Correct the invariance statement and scope positive result to LogReg |
| 147 | "Multi-seed: not run — CPU-only PyTorch here... single-seed caveat remains" directly contradicted by later entries and saved runs | Entries 152–156; `cnn_v3_multiseed`; `cnn_tta` | Mark as superseded and point to later multi-seed entries |
| 173–176 | Latest combined/TTA entries accurate | `combined_pipeline/REPORT.md`, `cnn_tta/REPORT.md` | Keep; add final audit/correction entry with test result 259 passed and links |

### `reports/RESEARCH_PLAN_JAN.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 3 | Date 2026-12-23; no update marker | Updated plan | Add update date/status marker |
| 60–65 | Target-norm status says "tree models are invariant by construction"; shift-aware fusion result lacks seed scope; no combined pipeline outcome | `target_normalization/REPORT.md`; `combined_pipeline/REPORT.md`; `shift_aware_fusion/REPORT.md` | Correct tree claim; add HistGB harm, seed-42 scope, combined-pipeline no-shift-gain result |
| 68–69 | Matched-PSF called "main open intervention" | Lines 74–78 say both run; `psf_matching/REPORT.md` | Mark as completed/remove "open" wording |
| 94–108 | Contributions quote single-seed CNN `0.71/0.59`; negative map omits newer mitigations/interventions | `multiseed_cnn_summary.csv`; all newer reports | Update to 3-seed means; expand negative map with caveats |
| 110–116 | "Evidence still needed" lists multi-seed CNN and PSF/morphology as still needed | Completed reports | Mark those done; add source-only selection rule and remaining open items |
| 142–143 | Kill criterion "CNN multi-seed not feasible on GPU" unresolved | Entries 152–156 show completed on CUDA GPU | Mark resolved |
| 153–154 | "Multi-seed CNN... Blocked here: CPU-only PyTorch"; DR listed as future | `EXPERIMENT_LOG` 152–176; `domain_randomized_features/REPORT.md` (DR done, hurts clean transfer); masked SSL still open | Update statuses |

### `reports/lens_physics_v3/PROTOCOL_AUDIT.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 20–36 | Says the only test-label-informed choice is the fusion weight sweep, with deployed weight fixed 0.5; omits later test-informed choices and transductive fits on unlabeled target test data | New `MODEL_SELECTION_2026-12-24.md`; `target_normalization`/`adabn`/`evaluation`/`combined_pipeline` scripts | Add dated addendum: primary benchmark clean, but later experiments/method choices were target-test-informed; list transductive label-free uses; link disclosure file |
| 49–50 | "CNN: single seed (42)" | `cnn_v3_multiseed/REPORT.md`; `cnn_tta/REPORT.md`; combined pipeline; seed-scoped fusion analyses | Update CNN seed scope precisely |
| 69 | "CNN results are single-seed; only feature models have seed-level uncertainty" | Same | Update: plain/TTA CNN 3 seeds; fusion/style/operational still seed-42 |

### `reports/lens_physics_v3/target_normalization/REPORT.md` and `scripts/target_normalization_v3.py`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| report 16–19; script 10–12 | "for HistGradientBoosting (and any tree model) every per-feature monotone transform is a mathematical no-op" without prediction-time caveat | `combined_pipeline/REPORT.md`: HistGB moment matching `-0.11572` D1 (`-0.116`) and `-0.14001` D2 (`-0.140`) | Correct: invariance applies to training-time monotone transforms; prediction-time target rescaling moves thresholds/bin boundaries. Update report and docstring |
| report 31–33, 42–47 | "only adaptation positive in both directions", "useful component" not scoped to LogReg/single seed | Combined pipeline tree result; report limitations already say one model family | Add dated update/caveat in report; scope claims; note transductive and model-specific |

### `reports/cnn_v3_multiseed/REPORT.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 54–55 | "TTA was evaluated only for seed 42. Combining TTA with the seed ensemble is open." | `cnn_tta/REPORT.md`; `combined_pipeline/REPORT.md` | Update: TTA run for all 3 seeds; combined pipeline evaluated; list remaining open multi-seed re-runs |
| 46–47 | Says numbers supersede README/evidence synthesis; now true after this audit | — | Keep; link recomputed paired deltas |

### `reports/lens_physics_v3/LENS_PHYSICS_REPORT.md`

| Line(s) | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| 249–260 | Section 10 paired table uses seed-42 CNN; values mismatched with new 3-seed mean evidence | `multiseed_cnn_summary.csv`; recomputed CSV | Add dated addendum at end with updated paired comparisons and explicit historical scope; do not rewrite historical seed-42 table |
| 293–327, 397–409 | Sections 12/15 fusion/AdaBN use seed-42 CNN; still valid for that seed | `ensemble/`, `adabn/` reports | State in addendum that these sections remain seed-42 and are not multi-seed re-runs |
| 478–479 | "CNN reference is a single seed (42)... comparisons inherit seed uncertainty" is stale as a current limitation | `cnn_v3_multiseed`; `cnn_tta`; `combined_pipeline` | Add dated addendum revising limitation and linking new results; leave original section as historical record with scope note |

### Asset/report seed-scope and recommendation notes

| File:line | Current claim / issue | Source of truth | Required fix |
|---|---|---|---|
| `reports/lens_physics_v3/operational/OPERATIONAL_REPORT.md`:7–8, 93–95 | Models omit seed scope; recommendation "Fusion is best ranking model in D1_TO_D2" based on seed-42 CNN/fusion; combined 3-seed TTA pipeline does not beat feature under shift | `combined_summary.csv`; `ensemble/` uses seed-42 | Add seed-scope note/addendum and qualify recommendation (in-distribution fusion best; under shift feature-only preferred; 3-seed TTA fusion worse) |
| `reports/lens_physics_v3/shift_aware_fusion/REPORT.md`:7, 39–44 | Inputs/limitations say single seed 42 (accurate) but no note that the rule was chosen after fixed fusion failed or combined 3-seed result | `combined_pipeline/REPORT.md`; selection disclosure | Add dated note: seed-42 result; combined 3-seed TTA agreement fusion `0.9918/0.7347/0.8085`; post-hoc design disclosure link |
| `reports/lens_physics_v3/combined_pipeline/REPORT.md`:11–13, 30–55 | Accurately reports numbers, but should disclose post-hoc selection of components/rules on target-test scores; limitation omits seed-42 feature member/feature seed scope and target-test-informed design | New selection disclosure; script artifacts | Add limitation/disclosure paragraph linking `MODEL_SELECTION_2026-12-24.md` |
| `reports/physics_vs_fingerprint/REPORT.md`:37–44, 89 | Uses seed-42 predictions; limitation "CNN results single seed (42)" is historical but headline claims not re-run with 3-seed CNN | `cnn_v3_multiseed/REPORT.md` | Add update note: style decomposition computed from seed-42 saved predictions; 3-seed re-run is open/UNVERIFIED |
| `reports/CHALLENGE_CONTEXT.md`:49–54 | Shows seed-42 CNN `0.9864/0.7103/0.5925` and fusion without seed labels; says submission pipeline not yet built | `multiseed_cnn_summary.csv`; `write_submission_v3.py` + `src/lensed_agn/submission.py`; combined pipeline | Update numbers to 3-seed means/5-seed features or label seed-42; fix submission-pipeline status |
| `docs/PROJECT_PLAN.md`:261, 267, 270 | Addendum says moment matching positive in both directions unscoped; multi-seed CNN "not yet run, CPU-only"; DR "not yet run" | `combined_pipeline`; `cnn_v3_multiseed`; `domain_randomized_features/REPORT.md` | Update addendum line items to current state; keep masked SSL/TENT/FDA as open |
| `reports/PROJECT_HANDOFF.md`:3–21, 44–46 | Presented as current handoff but describes superseded v1 4,000-object dataset (E2 0.940, E3 0.951, E4 0.417–0.500) | README/CURRENT_STATUS/raw_v3 reports | Add prominent historical/superseded banner pointing to current docs; do not rewrite historical results |
| `reports/ELI5_EXPERIMENT_DECISIONS.md`:1–53 | Describes first 4,000-object E1/E2/E3 runs as if current without historical note | Same | Add brief historical note/pointer |
| `reports/E1_E2_E3_AUDIT.md`:1–9 | Audit explicitly dated 2026-12-12 of v1 800-object test; may be read as current | Same | Add brief historical note/pointer |
| `reports/lens_physics_v3/definitive/DEFINITIVE_RESULTS.md`:3–5 | Correctly labels CNN/fusion seed 42, but does not point to superseding multi-seed results | `cnn_v3_multiseed/REPORT.md`; `combined_pipeline/REPORT.md` | Add dated update pointer without changing historical table |
| `reports/README.md`:7–16, 28 | Index lacks new audit/selection docs; `PROJECT_HANDOFF.md` described as handoff without "historical v1" label; lens_physics row doesn't mention new paired delta artifact | New files; reports tree | Add index rows/links and historical label |

### Documents checked with no numeric edits required

- `docs/RESEARCH_QUESTIONS.md`: question list, no numeric/result claims; leave questions intact.
- `docs/PROJECT_OVERVIEW.md`, `docs/REPOSITORY_GUIDE.md`: methodological guidance; no numeric claims that conflict with saved results.
- `reports/lens_physics_v3/psf_matching/REPORT.md`, `morphology_interventions/REPORT.md`, `band_ablation/REPORT.md`, `svm/REPORT.md`, `leakage_sensitivity_v3/REPORT.md`, `extended_features/REPORT.md`, `domain_randomized_features/REPORT.md`, `cnn_tta/REPORT.md`, `combined_pipeline/REPORT.md` (numbers verified; only disclosure/seed-scope notes added where listed above).
- `README.md`: test count `259 passing` verified.
- `EVIDENCE_SYNTHESIS.md` RQ1/RQ2/RQ4 values verified against saved reports; RQ4 CNN evidence needed style-analysis seed scope note.
