# Target-Side Feature Normalisation

**Date:** 2026-12-23 (updated 2026-12-24 with HistGB caveat)
**Script:** [`scripts/target_normalization_v3.py`](../../../scripts/target_normalization_v3.py)
**Tests:** [`tests/test_target_normalization_v3.py`](../../../tests/test_target_normalization_v3.py) (7 passed)
**Artifacts:** `target_normalization_summary.csv`, `target_normalization_paired_deltas.csv`, `target_normalization_results.json`
**Model:** StandardScaler + LogisticRegression trained per setting on the source train split; 500 bootstrap resamples.

## 1. Question

Can a label-free re-shaping of the unlabeled target features recover some of
the cross-pipeline loss?  Four transforms fitted on the target only (no target
labels): z-score, median/IQR, quantile-to-Gaussian, and moment matching to the
source training statistics.

**Why LogReg:** for HistGradientBoosting and any tree model, every per-feature
monotone transform is a mathematical no-op *during training* (splits only see
order).  That invariance does **not** apply when a transform is fitted on the
target at prediction time and applied to source-trained bin thresholds: the
rescaling moves objects across learned bin boundaries.  A later combined-pipeline
test (`../combined_pipeline/REPORT.md`) confirmed that moment matching hurts
HistGB (`-0.116` `D1_TO_D2`, `-0.140` `D2_TO_D1`).  The experiment in this report
is therefore meaningful only for a scale-sensitive model, so a scaled logistic
regression is trained inside the script.

## 2. Results (ROC-AUC, paired delta versus none)

| Transform | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| none | 0.9326 | 0.5937 | 0.7589 |
| target z-score | 0.6832 (**−0.249**) | 0.5476 (**−0.046**) | 0.6729 (**−0.086**) |
| target robust | 0.6575 (**−0.275**) | 0.5176 (**−0.076**) | 0.6886 (**−0.070**) |
| target quantile-Gaussian | 0.6053 (**−0.327**) | 0.5327 (**−0.061**) | 0.6440 (**−0.115**) |
| target moment match | 0.9324 (−0.0002) | **0.6028 (+0.0092)** | **0.7785 (+0.0196)** |

Bold = 95% CI excludes zero.  Moment matching is the only transform that helps
under shift, and it is neutral in-distribution.  Its average-precision gains are
larger (`+0.020` / `+0.074`) and recall at 1% FPR improves by `+0.021` / `+0.116`.

## 3. Interpretation

Aggressively re-shaping the target (making it "look standard") destroys the
information the source model relies on: the model was fitted to the source
distribution, and re-standardising the target breaks the relation it learned.
Aligning the target's first two moments to the source, by contrast, is a mild
correction in the right direction and gives a small, statistically consistent
gain in both transfer directions for this model family.  This is the only
adaptation tested in this project that is positive in both directions **for
LogReg at seed 42**, and it is cheap (no training, no target labels).  It does
not transfer to HistGB trees (combined-pipeline result: `-0.116` / `-0.140`), so
the positive finding is model-specific and must not be described as a general
adaptation.

It does not close the gap: `+0.02` AUC against a `~0.24` transfer gap.  It is a
useful component for LogReg only, not a solution; on HistGB trees it is actively
harmful (`-0.116` / `-0.140`).

## 4. Limitations

- Transductive: the transform uses the unlabeled target test features.
- Moment matching assumes a location/scale shift; it cannot correct conditional
  changes such as the direction reversals found by the feature evidence.
- One model family (LogReg) and one seed (42); conclusions do not automatically
  extend to neural networks or tree models.  A later HistGB test in the combined
  pipeline found large negative deltas (`-0.116` / `-0.140`), confirming that
  the positive result is model-specific.
- The transform is applied at prediction time; tree models are invariant to
  monotone transforms during training but not to prediction-time rescaling of
  their learned split thresholds.
