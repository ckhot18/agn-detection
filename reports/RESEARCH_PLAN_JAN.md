# Research Plan Until the January Test Set

**Date:** 2026-12-23
**Objectives:** (1) find lenses - binary yes/no per image; (2) produce genuinely
publishable research together with the challenge team.
**Constraints:** test set arrives in January; official metric and validation
composition unpublished; RTX 2050 4 GB VRAM, 8 GB RAM, ~40 GB free disk; two
simulated pipelines only (`D1` SLSim, `D2` SIMCT), no real data.

---

## Priority 0 - Cutout-level leakage audit (do first, this week)

**Observation.** The manifest has 199,996 objects but only **100,000 distinct
8-digit simulation IDs**. Within one pipeline every numeric ID appears exactly
twice, once as a lens and once as a non-lens (e.g. `D1_L00000000` and
`D1_N00000000`). `D1` IDs span `00000000-04999999` and `D2` IDs
`02000000-02499999`, i.e. the same cutout index with a pipeline offset. The
challenge notes describe `50,000 cutouts x 4 simsets`, so the lens/non-lens
pair of one cutout is very likely generated from the same field.

**Problem.** `manifest_v3.leakage_group_id` currently equals `object_id`, and
the frozen splits are object-level. If cutout pairs are split across
train/val/test, fields leak and in-distribution scores are optimistic. This
affects every result, the paper, and the submission.

**Protocol.**
1. Verify the pairing by comparing outer-annulus statistics and pixel
   correlations for many `L`/`N` pairs of the same ID (and D1 vs D2 pairs with
   the same cutout index). Decide whether the group is "ID within pipeline" or
   "cutout index".
2. Rebuild splits with cutout-level grouping (`GroupShuffleSplit` inside the
   same pipeline x class strata), keeping the 70/15/15 sizes.
3. Re-run the feature benchmark (fast, minutes) on the grouped splits and
   compare with the current numbers. Re-train the CNN only if the drop is
   material, since it costs GPU-hours.
4. Update README, report, and evidence synthesis with the outcome either way.

**This is paper material regardless of the outcome:** a documented pitfall of
simset-level evaluation in simulation-based lens searches.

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

### 1.3 Robustness
- Matched-PSF intervention (estimate the effective PSF from point-like peaks,
  convolve the sharper pipeline to match) - the main open intervention.
- Morphology-specific interventions (arc strength, peak separation) where
  physically meaningful.
- Keep every intervention single-property and paired-bootstrap evaluated.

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
| Week 1 (now) | Cutout leakage audit + grouped splits + feature benchmark rerun; submission writer; request subtype labels and official metric |
| Week 2 | Multi-seed CNN + TTA; target-side feature normalisation; matched-PSF intervention |
| Week 3 | Morphology interventions; final model selection; figures and paper outline |
| Week 4 | Official validation integration; submission freeze; internal paper draft |
| January | Test-set submission, then revise the paper with the final results |

## Decision points / kill criteria
- **Grouped splits change the headline numbers materially** -> the paper becomes
  the leakage + domain-shift study; update every report before any further tuning.
- **CNN multi-seed not feasible on the GPU** -> keep one seed, state it, and
  weight the paper toward the feature model.
- **Official metric turns out to be threshold-based** -> prioritise threshold
  transfer and the candidate-selection analysis.
- **Subtype labels unavailable** -> no doubles/quads classifier; report peak
  counts descriptively only.

## Immediate next actions
1. Cutout leakage audit and grouped-split benchmark.
2. Submission writer skeleton with tests.
3. Email request to the organisers for (a) doubles/quads labels, (b) the
   official metric, (c) the validation set definition.
