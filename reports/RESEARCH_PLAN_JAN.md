# Research Plan Until the January Test Set

**Date:** 2026-12-23 (status updated 2026-12-26)
**Objectives:** (1) find lenses - binary yes/no per image; (2) produce genuinely
publishable research together with the challenge team.
**Constraints:** test set arrives in January; official metric and validation
composition unpublished; RTX 2050 4 GB VRAM, 8 GB RAM, ~40 GB free disk; two
simulated pipelines only (`D1` SLSim, `D2` SIMCT), no real data.

---

## Priority 0 - Leakage / grouping audit (resolved 2026-12-23)

**Question.** Manifest objects pair into 100,000 numeric IDs (one lens and one
non-lens per ID within a pipeline; `D2` IDs offset by 2,000,000), while
`leakage_group_id` equals `object_id`.

**Outcome.**
- Same-ID objects are unrelated: RA/DEC differ, and outer-region pixel
  correlations, background levels, and peak positions are indistinguishable
  from random pairs (`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`).
- A separate, unrelated phenomenon: a full g-band scan finds a continuous
  near-duplicate relationship - 267,209 strict pairs, 11.2% of objects, a
  10,361-object giant component, and no threshold that yields clean groups.
- `raw_v2` splits already keep the ID pairs together, so no historical
  correction is needed.

**Decision.** Retain the object-level splits. Similarity-based grouping is not
a well-defined unit, and the grouping machinery stays available but inactive
(`reports/splits_v3/GROUPING_DECISION.md`). No grouped re-run is required.

**Consequence.** In-distribution numbers measure performance within a
self-similar simulation family, not on independent fields. This is stated in
the README and the evidence synthesis.

---

## Objective 1 - Lens finding (binary yes/no)

### 1.1 Evaluation and submission readiness
- Internal leaderboard on grouped splits: ROC-AUC, AP, recall@1% FPR,
  precision at 5%/1% prevalence, top-X% candidate purity.
- Submission writer CLI (`object_id, score`): schema-agnostic core, tested with
  a fake schema, one-line change when the real schema is published.
- Integrate the official validation set as soon as it is released and select
  the final threshold there (our calibration study shows source thresholds do
  not transfer).

### 1.2 Model improvements, ranked by expected value / effort
| Rank | Experiment | Expected effect | Cost |
|---|---|---|---|
| 1 | Grouped-split re-validation (Priority 0) | Corrects the baseline; may change conclusions | low |
| 2 | Multi-seed CNN (3-5 seeds) + dihedral TTA | Removes the single-seed caveat, small AUC gain | GPU days |
| 3 | Target-side feature normalisation (unsupervised z-score/quantile on unlabeled target) | Cheap domain adaptation in feature space; could raise cross-pipeline AUC | low |
| 4 | Shift-aware fusion (choose feature-only vs blend from target statistics, not fixed `w`) | Avoids the `D2_TO_D1` fusion failure | medium |
| 5 | Incomplete-band model (already done) + band-mask augmentation | More realistic if test simsets miss bands | low |
| 6 | Doubles/quads sub-classifier | New capability, but **blocked**: subtype labels are not in our files; request the label tables from the organisers | blocked |
| 7 | Larger/new CNN architecture | Diminishing returns vs the domain gap | high |

**Status (2026-12-24):** dihedral TTA done for all three CNN seeds (per-seed gains for MIXED/D1_TO_D2, mixed D2_TO_D1; 3-seed TTA ensemble `0.9907/0.6844/0.5691`); multi-seed retraining done for three seeds (CNN `0.9879 ± 0.0013` MIXED, `0.6659 ± 0.0440` D1_TO_D2, `0.5661 ± 0.0264` D2_TO_D1; the single seed was optimistic under shift). Target normalisation done: moment matching is positive in both directions **for LogReg only** (`+0.0092` / `+0.0196`), aggressive target re-scaling is harmful, and prediction-time moment matching hurts HistGB (`-0.116` / `-0.140`) because it moves objects across learned bin thresholds (trees are invariant to monotone transforms during training, not at prediction time). Shift-aware fusion done (seed-42 CNN): agreement weighting improves the worst direction over fixed 0.5 (`0.8049 -> 0.8142`) but not feature-only (`0.8946`). Combined pipeline (3-seed TTA CNN + feature model, with/without moment matching and fixed/agreement fusion) done: best MIXED `0.9918`, no shift gain (fixed 0.5 plain `0.7438/0.7949`; agreement plain `0.7347/0.8085` vs plain feature `0.7446/0.8946`). Post-hoc choices and the frozen source-only January rule (2026-12-26) are in `reports/MODEL_SELECTION_2026-12-24.md` and `reports/JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`.

### 1.3 Robustness
- Matched-PSF intervention (estimate the effective PSF from point-like peaks,
  convolve the sharper pipeline to match) - completed 2026-12-23; see status
  below.
- Morphology-specific interventions (arc strength, peak separation) where
  physically meaningful.
- Keep every intervention single-property and paired-bootstrap evaluated.

**Status (2026-12-24): both run.** Matched PSF: D2 is broader in every band; blurring
D1 to match significantly hurts (MIXED D1 -0.0437, D2_TO_D1 -0.1911) and leaves
pipeline separability unchanged (0.9845 -> 0.9869). Morphology: the ranking is
rotation invariant (deltas <= 0.0008), separation-sensitive, and direction-inconsistent
for second-image flux changes. Reports under `reports/lens_physics_v3/`.

---

## Objective 2 - The publishable result

### Recommended paper (A)
**"Simulation-induced domain shift in lensed-AGN searches: what transfers from
SLSim to SIMCT, and what does not."**

- Framing: a benchmark + diagnostic study with a positive feature method and an
  honest negative map of mitigations.
- Authors: this project plus the challenge/simulation team (the organisers
  explicitly invite methodology contributions for co-authorship).
- Venue: MNRAS or A&A; a shorter ML-for-astronomy workshop version is optional.

**Contributions**
1. First systematic cross-pipeline benchmark for lensed-AGN detection:
   in-distribution 0.98-0.99 vs cross-pipeline 0.74/0.90 (five-seed feature means)
   and 0.67 ± 0.04 / 0.57 ± 0.03 (three-seed CNN mean).
2. A calibration-free physics-informed feature set that transfers
   substantially better (+0.103 ± 0.006 `D1_TO_D2`, +0.224 ± 0.010 `D2_TO_D1`
   AUC over the historical baseline, five-seed mean ± SD; 5/5 seeds positive),
   decomposed per feature: achromatic multi-peak consistency and asymmetry
   transfer, relative band ratios and centroid offsets reverse.
3. A negative map: CORAL, DANN, AdaBN, post-hoc calibration, target moment
   matching on HistGB, fixed-weight fusion, and stability-based feature
   selection do not close the gap; matched-PSF, morphology, and single-property
   image interventions do not explain it; domain-randomised training hurts
   clean transfer; target moment matching helps LogReg only and TTA/fusion give
   small or model-specific gains.
4. Operational consequences: threshold non-portability and prevalence-aware
   candidate selection.
5. A documented near-duplicate leakage pitfall (11.2% of objects in strict
   pairs; no usable grouping threshold; object-level splits retained and
   sensitivity bounded) and a protocol/disclosure audit.

**Evidence still needed before submission**
- Priority 0 resolved; multi-seed CNN, matched-PSF, and morphology interventions
  completed.
- A final practical recommendation validated without target-test peeking
  (frozen 2026-12-26 source-only rule in
  `reports/JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`, config
  `reports/january_selection_freeze_2026-12-26.json`).
- Re-runs of seed-42-only analyses (fixed/shift-aware fusion, style
  decomposition, operational evaluation, combined feature member) with the
  3-seed CNN, or explicit seed-scope limitations kept.
- External validation if any becomes possible (official validation/test,
  third simulator, real lenses) - otherwise stated as a limitation.

### Alternative papers
| Option | Core claim | Risk |
|---|---|---|
| B | "Achromatic multi-peak features for lensed-AGN detection" - focused method paper | Smaller story; needs a stronger final model |
| C | "Evaluation pitfalls in simset-level lens searches" (leakage, balanced tests, threshold transfer) | Sharp and useful but narrow; best as part of A |
| D | "Masked-band learning for incomplete multi-band observations" | Needs non-MCAR missingness to be convincing |

Recommendation: **A**, with **B** as the positive-method core and **C** folded in.

---

## Timeline

| Week | Work |
|---|---|
| Week 1 (now) | ~~Cutout leakage audit + grouped splits~~ (resolved: no grouping change); submission writer; request subtype labels and official metric |
| Week 2 | Multi-seed CNN + TTA; target-side feature normalisation; matched-PSF intervention |
| Week 3 | Morphology interventions; final model selection; figures and paper outline |
| Week 4 | Official validation integration; submission freeze; internal paper draft |
| January | Test-set submission, then revise the paper with the final results |

## Decision points / kill criteria
- ~~**Grouped splits change the headline numbers materially**~~ -> resolved: no
  grouping change; the similarity limitation is documented instead.
- ~~**CNN multi-seed not feasible on the GPU**~~ -> resolved: three seeds
  trained on CUDA (`torch 2.14.1+cu130`); the single seed was optimistic under
  shift, and the feature model remains ahead cross-pipeline.
- **Official metric turns out to be threshold-based** -> prioritise threshold
  transfer and the candidate-selection analysis.
- **Subtype labels unavailable** -> no doubles/quads classifier; report peak
  counts descriptively only.

## Immediate next actions
1. Submission writer skeleton with tests. **Done:** `scripts/write_submission_v3.py` + `src/lensed_agn/submission.py`.
2. Organizer request for (a) doubles/quads labels, (b) the official metric,
   (c) validation-set definition, and (d) data licence/derived-artifact sharing
   terms. **Draft only (not sent):** `reports/DATA_TERMS_EMAIL_DRAFT.md`; log in
   `reports/DATA_TERMS_CORRESPONDENCE_LOG.md`. User must add the address/send.
3. Multi-seed CNN and TTA. **Done** for three seeds (`reports/cnn_v3_multiseed/`,
   `reports/lens_physics_v3/cnn_tta/`); fixed/shift-aware fusion, operational,
   and style analyses still need multi-seed re-runs.
4. Domain-randomised training **done** (`reports/lens_physics_v3/domain_randomized_features/`):
   helps randomised renderings but hurts clean transfer. Masked self-supervised
   pretraining remains open.
5. Freeze the source-only model/feature selection rule before January.
   **Done 2026-12-26:** `reports/JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`
   and `reports/january_selection_freeze_2026-12-26.json` (frozen before test
   data); still record the source-validation table for all candidates before
   seeing test labels.
