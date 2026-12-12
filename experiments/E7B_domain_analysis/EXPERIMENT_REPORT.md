# E7B: Simulation-domain signature investigation

## Scope

E7B investigates why the frozen 56-column E1 v1 representation separates SLSim and SIMCT so strongly. It is a descriptive diagnostic only: no feature was changed, removed, corrected, or supplied to a lens classifier as a domain score.

The table contains 4,000 unique objects: 2,000 per pipeline, with 1,000 lenses and 1,000 non-lenses in each pipeline. All 56 feature values are finite under the E1 schema validator. The domain-classifier validation split reuses E4's persisted mixed partition: 3,200 source-train objects and 800 mixed source-validation objects.

## Domain classifier

An Extra Trees classifier (400 trees, `min_samples_leaf=2`, `max_features=sqrt`, balanced classes) predicts `SIMCT` versus `SLSim` from E1 features:

| Evaluation | ROC-AUC | AP | Objects |
|---|---:|---:|---:|
| E4 mixed validation | 0.987 | 0.988 | 800 |
| Five-fold out-of-fold, all objects | 0.987 | 0.988 | 4,000 |
| Five-fold out-of-fold, non-lenses only | 0.989 | — | 2,000 |
| Five-fold out-of-fold, lenses only | 0.989 | — | 2,000 |

Domain separation therefore remains when comparing like class with like class. It cannot be attributed solely to the two pipelines having a different balance of lensed and non-lensed examples.

## What differs at feature level

The full table of pipeline means, pooled-standard-deviation differences, histogram-overlap coefficients, and one-feature domain ROC-AUC values is [feature_domain_statistics.csv](outputs_v1/feature_domain_statistics.csv). A univariate score reports separability as `max(AUC, 1 - AUC)`, because the direction is not intrinsically meaningful.

Examples with high pooled domain separability include:

| Feature | Univariate domain separability | Distribution overlap | SIMCT minus SLSim standardised mean difference |
|---|---:|---:|---:|
| `g_central_aperture_r2` | 0.727 | 0.804 | -0.140 |
| `g_central_aperture_r5` | 0.665 | 0.839 | -0.108 |
| `i_noise_mad` | 0.663 | 0.737 | +0.246 |
| `g_background` | 0.647 | 0.778 | -0.250 |
| `g_peak_snr` | 0.644 | 0.814 | -0.088 |
| `z_ellipticity` | 0.623 | 0.815 | +0.395 |

No single feature accounts for the multivariate ROC-AUC near 0.99. Many modest, partially correlated differences combine in the domain classifier. See the [Spearman correlation matrix](outputs_v1/spearman_correlation.csv) and [heatmap](outputs_v1/plots/correlation_heatmap.png).

## Class-conditional comparisons

Several features remain domain-separable inside both classes. For example, `y_positive_sum` has univariate separation 0.780 for lenses and 0.796 for non-lenses; `i_background`, `r_positive_sum`, `z_positive_sum`, `y_noise_mad`, and `z_radial_rms` also retain strong class-conditional separation. These outcomes are shown in [class-conditional distribution plots](outputs_v1/plots/class_conditional_distributions.png).

This is evidence that the two simulations produce different feature distributions beyond class composition. It does **not** establish whether the difference is an undesirable simulation artefact, a deliberate difference in source populations, a physically plausible observing difference, or a combination.

## Validation-only domain importance

Repeated permutation importance was measured on the E4 mixed validation partition, not on the classifier's training objects. The top ROC-AUC decreases after permutation were:

| Feature | Mean ROC-AUC decrease | Repeat SD |
|---|---:|---:|
| `z_background` | 0.0093 | 0.0007 |
| `i_noise_mad` | 0.0063 | 0.0012 |
| `g_central_aperture_r2` | 0.0055 | 0.0011 |
| `y_background` | 0.0051 | 0.0006 |
| `g_background` | 0.0037 | 0.0006 |
| `i_radial_rms` | 0.0031 | 0.0008 |

The complete ROC-AUC and AP importance table is [domain_permutation_importance.csv](outputs_v1/domain_permutation_importance.csv). A feature can have small permutation importance because correlated features substitute for it; importance is not a causal attribution.

## Interpretation: artefact, population difference, or unknown?

| Evidence category | Candidate features | Appropriate interpretation now |
|---|---|---|
| Likely sensitive to image-generation/processing conventions | `*_background`, `*_noise_mad` | These are image-level location/scatter statistics. They could reflect noise, sky treatment, scaling, or population brightness; current files lack enough calibration metadata to distinguish them. |
| Could reflect observing/PSF/source morphology or injection choices | `*_central_aperture_r2/r5`, `*_radial_rms`, `*_ellipticity` | Fixed-pixel concentration and shape measurements respond to PSF, centring, galaxy morphology, and image construction. They are not automatically artefacts. |
| Could reflect source-population or photometric/injection differences | `*_positive_sum`, `*_peak_snr` | These combine source brightness, noise scale, and detector/image conventions. Without calibrated fluxes and matched simulation truth tables, cause is unknown. |
| Geometry stack measurements | peak count, peak distances, stacked peak S/N | They contribute some domain information but are not dominant in validation importance. Their response can still depend on blending, PSF, and the five-band simulation construction. |

## Prioritised physical-investigation list

1. **`z_background`, `y_background`, `g_background`, `i_background`** — inspect image preprocessing, offsets, and whether values differ after conditioning on class and source brightness.
2. **`i_noise_mad`, `y_noise_mad`, `r_noise_mad`** — compare simulation noise, depth, PSF/convolution, and background-subtraction conventions; these are not verified noise maps.
3. **`g_central_aperture_r2/r5`** — inspect central concentration with representative cutouts and, if available, injected-source/lens truth parameters.
4. **`i/z/r/y_ellipticity` and `i/z/y_radial_rms`** — investigate PSF, galaxy morphology, centring, and cutout alignment; avoid interpreting them as intrinsic galaxy shapes before PSF information exists.
5. **`i/r/y/z_positive_sum` and `g/r_peak_snr`** — investigate source brightness distributions and unit/scaling conventions, not only lens physics.

## Outputs and limitations

- [Domain classifier report](outputs_v1/domain_classifier_report.json)
- [Feature statistics](outputs_v1/feature_domain_statistics.csv)
- [Permutation importance](outputs_v1/domain_permutation_importance.csv)
- [Feature correlation matrix](outputs_v1/spearman_correlation.csv)
- [Distribution, importance, and correlation plots](outputs_v1/plots)

The analysis detects and ranks distribution differences; it cannot establish their upstream cause. No domain correction should be applied until the simulation setup and available truth metadata are inspected. The next appropriate task is a targeted documentation/truth-table audit for the prioritised features, followed by a preregistered domain-robustness experiment—not automatic feature deletion.
