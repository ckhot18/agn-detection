# Research Plan Until the January Test Set

**Date:** 2026-12-23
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

**Status (2026-12-23):** dihedral TTA done (+0.0018 MIXED, +0.0060 D1_TO_D2, -0.0049 D2_TO_D1); multi-seed
retraining done for three seeds (CNN 0.9879 ± 0.0013 MIXED, 0.6659 ± 0.0440 D1_TO_D2,
0.5661 ± 0.0264 D2_TO_D1; the single seed was optimistic under shift). Target normalisation done: moment matching is positive in
both directions (+0.0092 / +0.0196), aggressive target re-scaling is harmful, and tree models are invariant
by construction. Shift-aware fusion done: agreement weighting improves the worst direction over fixed 0.5
(0.8049 -> 0.8142) but not feature-only (0.8946).

### 1.3 Robustness
- Matched-PSF intervention (estimate the effective PSF from point-like peaks,
  convolve the sharper pipeline to match) - the main open intervention.
- Morphology-specific interventions (arc strength, peak separation) where
  physically meaningful.
- Keep every intervention single-property and paired-bootstrap evaluated.

**Status (2026-12-23): both run.** Matched PSF: D2 is broader in every band; blurring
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
   in-distribution 0.98-0.99 vs cross-pipeline 0.74/0.89 (features) and
   0.71/0.59 (CNN).
2. A calibration-free physics-informed feature set that transfers
   substantially better (+0.10 `D1_TO_D2`, +0.24 `D2_TO_D1` AUC over the
   historical baseline), decomposed per feature: achromatic multi-peak
   consistency and asymmetry transfer, relative band ratios and centroid
   offsets reverse.
3. A negative map: CORAL, DANN, AdaBN, post-hoc calibration, and stability-based
   feature selection do not close the gap; single-property image interventions
   (background, noise, blur, brightness, band leave-one-out) do not explain it.
4. Operational consequences: threshold non-portability and prevalence-aware
   candidate selection.
5. (If Priority 0 confirms it) a documented cutout-pair leakage pitfall.

**Evidence still needed before submission**
- Priority 0 resolved.
- Multi-seed CNN.
- Matched-PSF and morphology interventions.
- A final practical recommendation validated on held-out data.
- External validation if any becomes possible (official test, third simulator,
  real lenses) - otherwise stated as a limitation.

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
- **CNN multi-seed not feasible on the GPU** -> keep one seed, state it, and
  weight the paper toward the feature model.
- **Official metric turns out to be threshold-based** -> prioritise threshold
  transfer and the candidate-selection analysis.
- **Subtype labels unavailable** -> no doubles/quads classifier; report peak
  counts descriptively only.

## Immediate next actions
1. Submission writer skeleton with tests. **Done:** `scripts/write_submission_v3.py` + `src/lensed_agn/submission.py`.
2. Email request to the organisers for (a) doubles/quads labels, (b) the
   official metric, (c) the validation set definition.
3. Multi-seed CNN when GPU time allows. **Blocked here:** CPU-only PyTorch.
4. Domain-randomised training and masked self-supervised pretraining - the two
   directions the evidence now favours.
