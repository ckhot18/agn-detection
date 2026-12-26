# Post-Hoc Model/Feature Choices and Source-Only Rule for the January Test Set

**Date:** 2026-12-24
**Status:** Disclosure of target-test-informed choices plus a **frozen** source-only rule for the January test set (frozen 2026-12-26). This document does not alter any saved result. Operative config: [`january_selection_freeze_2026-12-26.json`](january_selection_freeze_2026-12-26.json); frozen-rule summary: [`JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`](JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md).
**Related audit:** [`AUDIT_INCONSISTENCIES_2026-12-24.md`](AUDIT_INCONSISTENCIES_2026-12-24.md)

## 1. Why this document exists

Most of the experiments in this repository evaluate models on the frozen
held-out test splits of `raw_v3`. Multiple follow-up experiments compared
candidate methods on those same target test splits. That is legitimate for
exploratory scientific comparison, but it means the headline conclusions and
method choices are not a pre-registered model-selection procedure. This file
records the choices that were made after seeing target-test results so readers
can separate exploratory evidence from confirmatory claims.

No official challenge test data or labels were available during this work; all
target-test scores below come from the held-out splits of `raw_v3` (`D1_TO_D2`
tests on `D2`; `D2_TO_D1` tests on `D1`).

## 2. Target-test-informed choices found in the saved artifacts

| # | Choice | What was observed on target test | Where recorded | Consequence / status |
|---|---|---|---|---|
| 1 | Feature-set preference under shift (`lens_115` vs `physics_core` vs `e1_lens_171` vs `e1_56`) | Five-seed means: `physics_core` is best in `D1_TO_D2` (`0.7620 ± 0.0021` vs `lens_115` `0.7420 ± 0.0060`); `lens_115` is best in `D2_TO_D1` (`0.8965 ± 0.0017` vs `0.8799 ± 0.0038`) | `multiseed/multiseed_auc_summary.csv`; `LENS_PHYSICS_REPORT.md` §11 | Reported as direction-dependent exploratory finding; no single pre-registered subset was selected. `lens_115` was the pre-defined main feature table, but the recommendation "use core for D1" is test-informed |
| 2 | Fusion weight sweep and "best worst-case" weight | Test AUC sweep `w = 0.0..1.0`; best test `w` is `0.4` MIXED, `0.6` D1, `1.0` D2; `w=0.6` is the best worst-case fixed weight (`0.7607`) | `LENS_PHYSICS_REPORT.md` §12; `PROTOCOL_AUDIT.md` §2 | Explicitly a diagnostic on test labels. Fixed `w=0.5` was used for reporting/operational analysis, but `w=0.6` is not a validated deployment choice; no fixed weight is shift-safe |
| 3 | Agreement-weighted ("shift-aware") fusion rule | Rule tested after fixed-weight fusion failed; improves `D2_TO_D1` over fixed 0.5 (`0.8049 -> 0.8142`) but stays below feature-only (`0.8946`) | `shift_aware_fusion/REPORT.md`; `EXPERIMENT_LOG.md` 2026-12-23 | Rule has no fitted parameter, but its design and evaluation were prompted by target-test fusion failures. Seed-42 CNN only. Combined 3-seed TTA version reaches `0.9918/0.7347/0.8085` |
| 4 | Target-side transform choice and target moment matching | Four transforms compared on target test (LogReg): z-score/robust/quantile hurt everywhere; moment matching gave `+0.0092` D1 and `+0.0196` D2 | `target_normalization/REPORT.md`; later `combined_pipeline/REPORT.md` | Moment matching was selected as the only positive transform **for LogReg, one seed**. Later tested on HistGB where it hurts (`-0.116` D1, `-0.140` D2). It is transductive (uses unlabeled target test features). Do not generalise the positive result to trees or other models |
| 5 | Dihedral CNN TTA as a component | Seed-42 TTA positive MIXED/D1, negative D2; all three seeds later evaluated; 3-seed TTA ensemble `0.9907/0.6844/0.5691` | `cnn_tta/REPORT.md`; `EXPERIMENT_LOG.md` 2026-12-24 | Transform family is physically defined, but its adoption into the combined pipeline was informed by target-test gains. Seed 42 was the original seed; seeds 101/202 were added later; the ensemble (not the best test seed) was used in the combined pipeline |
| 6 | Combined pipeline stacking ("validated positives") | Components stacked because each was positive in isolation on target test; evaluated on the same target test splits. Agreement plain fusion is best MIXED (`0.9918`) but no shift gain (`0.7347/0.8085`); moment-matched feature hurts | `combined_pipeline/REPORT.md`; `combined_summary.csv` | Exploratory post-hoc composition; not a pre-registered selection. Feature member is seed 42; CNN member is 3-seed TTA ensemble. No combination beats the plain feature model under shift |
| 7 | Later method challengers kept/rejected relative to HistGB/`lens_115` | SVM linear/RBF, domain-randomised training, extended 120 features, robust selection at various k, and leakage-cleaned benchmark were compared on target test | `svm/`, `domain_randomized_features/`, `extended_features/`, `robust_selection/`, `leakage_sensitivity_v3/` reports | The default HistGB/`lens_115` was retained, but that retention is also informed by seeing these target-test comparisons. Robust selection's marginal D1 `k=20` result (`0.7493`) was not adopted; DR hurt clean transfer; SVM/extended features did not beat HistGB |
| 8 | Operational top-X% mode | Purity/recall evaluated at source threshold and at label-free top-1% quantile; top-1% gives high purity (~1.0) with only ~2% recall | `operational/OPERATIONAL_REPORT.md` | Quantile cut uses no target labels, but the choice to highlight top-1% as a recommendation came from target-test evaluation. Threshold `1%` is not a fitted parameter; treat as illustrative candidate budget |
| 9 | Paired comparison recomputation and CNN seed scope | Only seed-42 feature test predictions exist; recomputed pairwise deltas use seed-42 feature predictions against seed-42 CNN, plain 3-seed mean, and TTA ensembles | `analysis/cnn_multiseed_paired_deltas.csv`; `EVIDENCE_SYNTHESIS.md` | Feature five-seed means are unpaired descriptive statistics. Do not describe them as paired five-seed bootstrap comparisons |

### Choices that were fixed before target-test follow-ups (for context)

- Frozen object-level splits (`splits_v3.json`) and the main benchmark model
  defaults (`make_model` HistGB defaults inherited from `raw_v2`) were fixed
  before the `raw_v3` feature experiments; the protocol audit found no
  split overlap and no target-label fitting in the primary benchmark.
- The 115-feature schema and physics-core group definitions were specified as
  feature sets before the benchmark; later feature additions (120-feature
  extended set) were tested separately and not folded into the main 115-feature
  model.
- This list is based on what the saved reports and logs record. Whether any
  undocumented exploratory peeking occurred before those logs cannot be
  established from the repository; treat anything not explicitly documented as
  **UNVERIFIED** rather than pre-registered.

## 3. Frozen source-only selection rule for the January test set

**Goal:** choose the final model, feature set, and decision policy without
using January target labels or target-test performance feedback.

**Frozen status (2026-12-26):** the operative candidate list and decision
policy are fixed in
[`january_selection_freeze_2026-12-26.json`](january_selection_freeze_2026-12-26.json)
and summarised in
[`JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`](JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md).
It fixes the candidate pool to five-seed HistGB on `lens_115` and
`lens_physics_core`, plus `lens_115` `combined_masked` only if test inputs
contain missing-band objects; CNN/TTA/fusion and v4/verifier/SSL variants are
excluded from the default January choice as exploratory. The generic rule
below is retained for context.

### 3.1 Pre-registered candidate pool

Keep the pool small and fixed in advance:

1. `HistGB(lens_115)` — five-seed-averaged probabilities (or the pre-declared
   single seed-42 model only if compute/artifact constraints require it; fix
   this choice in advance).
2. `HistGB(lens_physics_core)` — five-seed-averaged probabilities.
3. If incomplete-band objects are expected in the test input, the pre-declared
   masked-feature pipeline for missing-band objects (trained/validated on the
   all-object splits); no per-test-case imputation rule is tuned on test.
4. Optional, only if the submission budget and protocol allow a second member:
   the 3-seed TTA CNN ensemble, with fusion rules **pre-declared** (for
   example fixed 0.5 or agreement rule). Do not add a member after seeing test
   scores.
5. Exclude target-side feature normalization (especially moment matching on
   HistGB), AdaBN, CORAL/DANN, and SVM/DR-trained variants from the default
   January pipeline: their target-test evidence is negative, model-specific, or
   weaker. They may be reported as diagnostic/exploratory results only.

### 3.2 Source-only selection criterion

Using only the frozen source training and source validation splits:

1. Train each candidate on its source training split(s) and evaluate on source
   validation splits. Because a transfer target may be either pipeline,
   evaluate pipeline-specific source validation for D1 and D2 (and `MIXED`
   validation as an in-distribution reference).
2. **Primary selection:** maximize the worst-case (minimum) source-validation
   ROC-AUC across the two pipeline-specific validation sets. Tie-break by
   `MIXED` validation ROC-AUC, then by the simpler model (fewer features,
   then fewer ensemble members).
3. Do **not** choose a per-direction feature set (e.g. switch to
   `physics_core` only when the target looks like D1) unless the target-style
   rule is fixed using source data only and the switching rule itself is
   validated source-only. At test time, use only pixel-derived information;
   do not use filenames or leaked metadata.
4. **Threshold / decision rule:** if a binary threshold is required, derive it
   from source validation for the pre-declared operating point (e.g. fixed FPR
   or prevalence-adjusted precision), or use a label-free score quantile
   (top-X%) if candidate inspection capacity is the objective. Do not reuse a
   raw source-F1 threshold blindly, since it does not transfer. Fix the
   operating mode before seeing test labels.
5. **Unlabeled test data:** no target-statistic fitting (no target moment
   matching, AdaBN, or transductive scaling). Label-free test-time
   augmentation such as fixed dihedral TTA is allowed only if it is already
   part of the frozen candidate definition. Do not iterate on test scores,
   thresholds, or model choices after seeing any January feedback.
6. **Freeze and record:** write a dated config naming the selected candidate,
   feature set, seeds, fusion rule, threshold/operating mode, and code commit
   before running the January submission. Report the source-validation table
   for all candidates, including rejected ones.

### 3.3 What counts as confirmatory vs exploratory

- **Confirmatory/January:** results from the pre-registered candidate and rule
  above, evaluated on the official test set without test-informed changes.
- **Exploratory/retrospective:** all target-test-guided findings in this repo
  (direction-specific feature preference, `w=0.6`, agreement fusion, moment
  matching, combined pipeline, operating-point illustrations). These remain
  useful evidence but should not be presented as pre-registered selection
  performance.

If the official validation set is released with labels before the test set,
it may be used as validation data under the challenge rules, but the chosen
model/threshold must still be frozen before evaluating the final test set and
any use of validation labels must be reported.

## 4. Addendum (later 2026-12-24): v4 and lens-model verifier choices

- **v4 feature design (`reports/lens_physics_v4/REPORT.md`).** The 83 v4
  features (matched multi-band detection, all-pair geometry, lens-galaxy-
  subtracted arc/azimuthal structure, cross-band coherence, scale/texture)
  and their extraction constants (arc annulus inner radius 3.5 px, azimuthal
  inner radius 3.0 px, smooth lens-galaxy model sigma 3.0 px) were designed
  after inspecting the v3 retrieval-failure audit. v4 target-test results
  (`lens_v4_83`, `lens_v3_v4_198`, `lens_v4_physics_core`) are therefore
  post-hoc/target-informed exploratory evidence, not a pre-registered
  prospective estimate. The source feature sets evaluated in the main v4
  benchmark were fixed before running the benchmark, and the frozen splits
  were unchanged.
- **Source-only ensemble/fusion rules.** The v4 feature-ensemble candidate and
  the rank-fusion blend weight for the verifier are selected on source
  validation only (worst-pipeline validation ROC-AUC with declared
  tie-breaks); fixed-weight and diagnostic comparisons are clearly labelled
  exploratory. Target-test labels never choose the ensemble member or blend
  weight. In the executed run, the selected feature ensemble was
  `val_optimized_all6` (a validation-weighted rank blend dominated by
  `lens_v3_v4_198`) for all three settings, with test MIXED `0.9858`,
  D1_TO_D2 `0.8002`, D2_TO_D1 `0.8993` AUC. The reliability-gated CNN fusion
  changed the pre-declared inverse-variance formula with no fitted weights;
  its target-test gains were limited to MIXED (`0.9891`), were below fixed-0.5
  and agreement weighting in MIXED, and were negative under both transfer
  directions. These fusion outcomes are exploratory/post-hoc, not a selected
  January default-pipeline change.
- **Lens-model verifier (`reports/lens_physics_v4/verifier_pilot/`).** The 13
  calibration-free physical verifier features, peak-detection settings, SIS
  residual definitions, and annulus/ellipse radii were informed by the v3
  retrieval failure modes and a small prototype. Standalone, appended, and
  rank-fusion verifier results on target test splits are therefore exploratory/
  post-hoc. They should not be used to alter the January default pipeline
  unless a source-only selection rule (as in section 3) selects them before
  target evaluation. Under the declared source-validation-selection rule
  (five-seed mean rank fusion), the selected baseline weight was `1.0` for
  MIXED/D1_TO_D2 (i.e. no verifier contribution) and `0.95` for D2_TO_D1
  (tiny AUC `+0.0017/+0.0020`, recall@1%FPR CI includes zero); standalone
  verifier transfer AUC was weaker than the v3/v4 feature baselines. Appended
  verifier columns improved MIXED and D2_TO_D1 AUC in seed-42 paired bootstrap
  but slightly reduced D1_TO_D2 AUC. These are exploratory findings, not a
  default-pipeline change.
- **Masked-band all-object benchmark (`reports/lens_physics_v4/incomplete/`).**
  The all-object splits and `splits_v3_all.json` were frozen before the
  combined-masked vs median-imputed comparison. `combined_masked` improves
  all-object AUC in all three settings, with larger gains on incomplete
  objects and mixed low-FPR recall under `ALL_D2_TO_D1`; because its
  validation threshold is selected on all validation rows while the
  complete-only threshold uses complete rows only, thresholds are not directly
  comparable. This experiment informs the incomplete-band contingency in
  section 3.1, not a replacement of the complete-object benchmark.
- **SSL pilot (`reports/self_supervised_v4/`).** A one-seed (42),
  subset-capped (8,000 source-training objects per setting), complete-object
  masked-band contrastive pretraining feasibility pilot; it uses only source
  training images, but its design and evaluation are exploratory and its
  scope does not cover the 80,947 incomplete-band objects. In the executed
  pilot, pretrained-minus-scratch seed-42 paired bootstrap AUC deltas were
  `+0.0104` MIXED (CI `+0.0083..+0.0127`), `-0.0163` D1_TO_D2 (CI
  `-0.0214..-0.0106`), and `+0.0831` D2_TO_D1 (CI `+0.0791..+0.0871`); both
  arms remained near/below chance under shift, so this is not evidence for a
  full-data or default-pipeline SSL model.
- **v4 feature-group ablations (`reports/lens_physics_v4/REPORT.md` section 4).**
  The seven v4 feature groups and the group-only/leave-one-group-out sets are
  defined in the v4 schema, but the full ablation suite and its interpretation
  are post-hoc/target-informed diagnostics on the frozen splits (five-seed
  means, no paired ablation error bars). They show complementary group effects
  (arc strongest in `MIXED`, pairs-only retrieval-efficient under `D1_TO_D2`,
  scale/texture important under transfer, arc's `D2_TO_D1` AUC vs R@1%FPR
  trade-off); no ablation set is promoted to a January default, and
  `v4_minus_detection` duplicates the already-evaluated `lens_v4_physics_core`.
- **No new target-side adaptation.** v4 ensembles and verifier fusion operate
  on source-fit models/predictions with label-free rank operations; no target
  moment matching, AdaBN, CORAL/DANN, or target-label fitting is used.
