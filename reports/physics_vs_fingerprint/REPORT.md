# Physics versus Simulator Fingerprint: Decomposing Lensed-AGN Detection

**Date:** 2026-12-23 (seed-scope note updated 2026-12-24)
**Script:** [`scripts/physics_vs_fingerprint_v3.py`](../../scripts/physics_vs_fingerprint_v3.py)
**Module:** [`src/lensed_agn/fingerprint.py`](../../src/lensed_agn/fingerprint.py)
**Tests:** [`tests/test_physics_vs_fingerprint_v3.py`](../../tests/test_physics_vs_fingerprint_v3.py) (14 passed)
**Artifacts:** `fingerprint_summary.csv`, `fingerprint_style_bins.csv`, `fingerprint_results.json`, `fingerprint_auc_by_style_bin.png`
**Protocol:** frozen `splits_v3.json`; saved held-out predictions of two frozen models.

## 1. Question

When a classifier identifies a simulated lensed AGN, is it using gravitational
lensing evidence or the rendering conventions of the simulation pipeline?  This
experiment separates the two using a *style score* `P(D2 | x)` learned from the
115 image-derived features on the MIXED training split.  Lens labels never enter
the style score, and target labels never enter the matching weights.

Three estimators:

1. **Within-style AUC** - lens AUC inside narrow style bins.  If it collapses
   towards chance, the ranking was style.
2. **Overlap-matched AUC** - target AUC after reweighting the target style
   distribution to overlap the source training distribution
   (`w_b = min(p_source(b), p_target(b)) / p_target(b)`).
3. **Style-only lens AUC** - a one-dimensional logistic model predicting the
   lens label from the style score alone, fitted on MIXED validation.  This is
   the part of the label that is confounded with simulator identity.

`explained_fraction = 1 - (residual - 0.5) / (overall - 0.5)`.

## 2. Results

Pipeline separability of the style score between the source reference and the
target test set is `0.984` (MIXED), `0.984` (D1_TO_D2) and `0.984` (D2_TO_D1):
the style score identifies the simulator almost perfectly in every setting.

| Model | Setting | Overall AUC | Within-style AUC | Matched AUC | Style-only lens AUC | Explained fraction (within / matched) |
|---|---|---|---|---|---|---|
| `lens_115` HistGB | MIXED | 0.9806 | 0.9754 | 0.9503 | 0.4892 | 0.011 / 0.033 |
| `lens_115` HistGB | D1_TO_D2 | 0.7446 | 0.7448 | 0.7674 | 0.4750 | -0.001 / -0.118 |
| `lens_115` HistGB | D2_TO_D1 | 0.8946 | 0.8938 | 0.8853 | 0.4769 | 0.002 / 0.024 |
| CNN-4 | MIXED | 0.9864 | 0.9848 | 0.9701 | 0.4892 | 0.003 / 0.014 |
| CNN-4 | D1_TO_D2 | 0.7103 | 0.7172 | 0.7054 | 0.4750 | -0.033 / 0.038 |
| CNN-4 | D2_TO_D1 | 0.5925 | 0.5957 | 0.6117 | 0.4769 | -0.035 / -0.032 |

Bootstrap intervals for overall and matched AUC are in `fingerprint_summary.csv`.
The matched estimate is the reweighted pooled AUC (the same estimator as its
interval); a per-bin weighted average is reported separately as
`matched_auc_binavg`.

## 3. Interpretation

**The simple fingerprint hypothesis is not supported.** If the models were
ranking by the global simulator style axis, lens AUC would collapse within
style bins and after overlap matching.  It does not: within-style and matched
AUC stay within about 0.03 of the overall AUC in every cell, and the style
score alone predicts the lens label at chance (`0.475-0.489`).  The lens label
is not confounded with pipeline identity in this class-stratified design, and
the global D1-versus-D2 direction is not where the lens signal lives.

**But the transfer failure is real and the CNN's is severe.** The CNN goes from
`0.9864` (MIXED) to `0.5925` (`D2_TO_D1`), and the feature model from `0.9806`
to `0.7446` (`D1_TO_D2`).  A model whose rule survived a simulator swap would
not do that.  The earlier feature evidence explains how both can be true:
`32/115` features reverse their lens/non-lens direction between pipelines (all
four relative band ratios do), `33/115` fall below chance on at least one
target, and background/noise features reach `0.3827` in `D2_TO_D1`.  The
pipeline-dependent information is **local and feature-specific**, not a single
global style direction that a one-dimensional probe can remove.

**Answer to the question.** For the feature model: a substantial part of the
signal is transferable lensing evidence (multi-peak achromatic consistency and
asymmetry keep their direction and discrimination), and a substantial part has
simulation-dependent meaning.  For the CNN: in-distribution performance is high
while cross-pipeline performance is near chance in one direction, so its
in-distribution success cannot be attributed to a transferable lensing rule.
Neither model is a pure style classifier, and neither is a pure lensing
detector.

## 4. Limitations

- The style score is a linear probe; nonlinear or interaction-level
  simulation structure is not captured.  The per-feature reversal analysis
  covers part of that gap, not all of it.
- Overlap matching reweights on observed style only.  It shares the standard
  assumption that no unmeasured style variable drives the residual difference.
- The matched AUC bootstrap holds the weights fixed, so the interval is
  conditional on the matching solution.
- CNN results are a single seed (42): this decomposition uses saved seed-42 CNN
  predictions and has not been re-run for the plain 3-seed/TTA CNN or combined
  pipeline (UNVERIFIED).  Feature results use seed-42 saved predictions; the
  five-seed feature means are similar but the decomposition itself was not
  re-run across feature seeds.
- Cross-pipeline AUC above chance demonstrates signal shared by both
  simulators, not proven gravitational-lensing physics.  A third simulator or
  real observations would be required for that claim.
