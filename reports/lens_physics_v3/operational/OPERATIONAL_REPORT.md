# Operational Reliability: How Useful Would the Detector Be?

**Date:** 2026-12-23 (seed-scope note added 2026-12-24)
**Script:** [`scripts/operational_evaluation_v3.py`](../../../scripts/operational_evaluation_v3.py)
**Data:** `operational/operational_prevalence.csv`, `operational_threshold.csv`,
`pr_curves_by_prevalence.png`
**Models:** E1 HistGB (seed 42), physics-informed HistGB (`lens_115`, seed 42),
CNN-4 (seed 42), rank fusion (seed-42 CNN + seed-42 `lens_115`, weight 0.5).
Same frozen splits and test objects.  These results are seed-42 operational
illustrations; the 3-seed TTA CNN/combined pipeline was not evaluated in this
operational analysis (see addendum below).

The repository test splits are balanced (~50% lenses), while the challenge
validation set has a realistic, imbalanced population.  ROC-AUC and recall at a
fixed false-positive rate (FPR) do not depend on prevalence; precision, F1, and
average precision do.  This report therefore states the prevalence assumption
with every precision-like number.

## 1. Threshold degradation at the source-selected threshold

The threshold is chosen by maximum F1 on the **source validation** split and
applied unchanged to the target test split.

| Setting | Model | Recall | FPR | Precision (balanced) | Balanced accuracy |
|---|---|---|---|---|---|
| MIXED | E1 HistGB | 0.903 | 0.138 | 0.868 | 0.882 |
| MIXED | `lens_115` | 0.928 | 0.076 | 0.925 | 0.926 |
| MIXED | CNN-4 | 0.958 | 0.087 | 0.917 | 0.936 |
| MIXED | fusion | 0.951 | 0.052 | 0.948 | 0.950 |
| D1_TO_D2 | E1 HistGB | 0.673 | **0.499** | 0.574 | 0.587 |
| D1_TO_D2 | `lens_115` | 0.805 | **0.475** | 0.629 | 0.665 |
| D1_TO_D2 | CNN-4 | 0.576 | 0.251 | 0.696 | 0.662 |
| D1_TO_D2 | fusion | 0.803 | 0.477 | 0.627 | 0.663 |
| D2_TO_D1 | E1 HistGB | 0.607 | 0.387 | 0.612 | 0.610 |
| D2_TO_D1 | `lens_115` | 0.861 | 0.234 | 0.788 | 0.814 |
| D2_TO_D1 | CNN-4 | 0.473 | 0.366 | 0.566 | 0.554 |
| D2_TO_D1 | fusion | 0.774 | 0.322 | 0.708 | 0.726 |

**The source threshold does not transfer.**  In `D1_TO_D2` the best feature
model flags 47.5% of non-lenses; a naive deployment would drown in false
positives.  AUC remains good (0.745); it is the decision threshold that breaks.

## 2. Precision at realistic prevalence (5% lenses)

| Setting | Model | Weighted AP | Precision at source threshold | Candidates per true lens |
|---|---|---|---|---|
| MIXED | E1 | 0.693 | 0.256 | 3.9 |
| MIXED | `lens_115` | 0.844 | 0.392 | 2.6 |
| MIXED | CNN-4 | 0.871 | 0.367 | 2.7 |
| MIXED | fusion | **0.902** | **0.489** | **2.0** |
| D1_TO_D2 | E1 | 0.128 | 0.066 | 15.1 |
| D1_TO_D2 | `lens_115` | 0.191 | 0.082 | 12.2 |
| D1_TO_D2 | CNN-4 | 0.163 | 0.108 | 9.3 |
| D1_TO_D2 | fusion | **0.279** | 0.081 | 12.3 |
| D2_TO_D1 | E1 | 0.126 | 0.076 | 13.1 |
| D2_TO_D1 | `lens_115` | **0.512** | **0.162** | **6.2** |
| D2_TO_D1 | CNN-4 | 0.082 | 0.064 | 15.7 |
| D2_TO_D1 | fusion | 0.251 | 0.112 | 8.9 |

At 1% prevalence all of these drop by roughly another factor of five (e.g.
`lens_115` in `D1_TO_D2`: precision 0.017, ~59 candidates per lens).  Under a
realistic prevalence the source-threshold detector is a weak candidate
generator cross-pipeline.

## 3. A conservative, label-free operating mode

Instead of a probability threshold, flag the top 1% of scored objects.  The
cut is a score quantile, so no labels are used; purity is then evaluated at a
prevalence.

| Setting | Model | Precision @5% prevalence | Candidates per lens | Recall |
|---|---|---|---|---|
| MIXED | all four | 1.000 | 1.0 | 0.020 |
| D1_TO_D2 | `lens_115` | 0.605 | 1.7 | 0.020 |
| D1_TO_D2 | CNN-4 | 0.184 | 5.4 | 0.016 |
| D1_TO_D2 | fusion | **1.000** | **1.0** | 0.020 |
| D2_TO_D1 | `lens_115` | **1.000** | **1.0** | 0.020 |
| D2_TO_D1 | CNN-4 | 0.295 | 3.4 | 0.018 |
| D2_TO_D1 | fusion | **1.000** | **1.0** | 0.020 |

At 1% prevalence the fusion top-1% stays at precision 1.0 in both directions,
and `lens_115` stays at 1.0 in `D2_TO_D1` (0.227 in `D1_TO_D2`).  The cost is
recall: only ~2% of lenses are found.  This is the honest shape of the
trade-off: **a high-purity, low-recall candidate selector is achievable even
under shift; a high-recall detector with a stable threshold is not.**

## 4. Recommendations

1. Do not reuse the source threshold on a new pipeline.  Choose it on the
   official validation set, or use a quantile-based flag rate.
2. If the goal is candidate inspection with limited capacity, prefer the
   top-X% mode and calibrate X to the inspection budget; purity can be high even
   cross-pipeline.
3. If the goal is recall, the cross-pipeline detector is not ready: at 5%
   prevalence the best feature model needs ~6-12 candidates per recovered lens.
4. For the seed-42 models in this report, fusion is the best ranking model
   in-distribution and in `D1_TO_D2`, but not in `D2_TO_D1`, where the CNN
   should be down-weighted (see `LENS_PHYSICS_REPORT.md` section 12).  This
   ranking does not carry over unchanged to the combined 3-seed TTA pipeline:
   under shift no fusion beats the plain feature model (`combined_pipeline`:
   fixed 0.5 `0.7438/0.7949`; agreement `0.7347/0.8085` vs feature
   `0.7446/0.8946` for `D1_TO_D2` / `D2_TO_D1`).  Post-hoc target-test-informed
   choices are disclosed in `reports/MODEL_SELECTION_2026-12-24.md`.
