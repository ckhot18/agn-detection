# Feature Evidence: Which `lens_115` Signals Transfer?

**Date:** 2026-12-23
**Script:** [`scripts/feature_evidence_v3.py`](../../../scripts/feature_evidence_v3.py)
**Data:** `feature_evidence/feature_evidence.csv`, `importance_seed_stability.json`,
`class_conditional_ecdfs.png`
**Protocol:** `splits_v3.json`, complete five-band objects; values are
uncalibrated image measurements, not physical fluxes.

## Questions and how each is answered

| Question | Measurement |
|---|---|
| Distinguishes lenses from non-lenses? | Univariate ROC-AUC on the `MIXED` test split, and within D1 / D2 |
| Distribution changes between D1 and D2? | KS statistic from the committed domain diagnostics |
| Retains predictive value in both directions? | Direction learned on the source **train** split, directed AUC measured on the target **test** split for `D1_TO_D2` and `D2_TO_D1`; `min_transfer` is their minimum |
| Stable across seeds? | Permutation importance (AUC drop) for HistGB with seeds 42/101/202 |

Permutation importance is highly stable across seeds: pairwise Spearman
correlations are **0.947 / 0.943 / 0.941** (mean **0.944**).

## Group summary (medians over the 115 features)

| Group | Median univariate AUC | Median KS (D1 vs D2) | Median `min_transfer` |
|---|---|---|---|
| multi_peak | 0.627 | 0.315 | **0.597** |
| shape_morphology | 0.449 | 0.241 | 0.523 |
| brightness | 0.664 | 0.355 | 0.510 |
| background_noise | 0.543 | 0.311 | 0.508 |
| multi_band_relative | 0.511 | 0.245 | **0.349** |

Multi-peak features retain the most predictive value in both pipeline
directions; relative band ratios retain the least.  Across all features the
correlation between KS and `min_transfer` is only **0.25**, so how
pipeline-separable a feature is does not by itself predict whether its lens
signal survives the shift.

## Most transfer-stable informative features

| Feature | Group | MIXED AUC | Transfer D1→D2 | Transfer D2→D1 | Importance (MIXED) |
|---|---|---|---|---|---|
| `peak_pair_sed_corr` | multi_peak | 0.727 | 0.745 | 0.710 | 0.0123 |
| `peak_count` | multi_peak | 0.698 | 0.740 | 0.682 | 0.0109 |
| `peak2_snr` | multi_peak | 0.701 | 0.682 | 0.697 | - |
| `peak2_to_peak1_snr` | multi_peak | 0.681 | 0.696 | 0.674 | - |
| `peak_pair_flux_ratio` | multi_peak | 0.672 | 0.669 | 0.674 | 0.0001 |
| `g_asymmetry` | shape | 0.327 | 0.660 | 0.683 | 0.0073 |
| `r_asymmetry` | shape | 0.336 | 0.625 | 0.699 | 0.0001 |
| `y_asymmetry` | shape | 0.260 | 0.617 | 0.830 | 0.0053 |

`peak_pair_sed_corr` is the best of both worlds: high in-distribution
discrimination, high permutation importance, and the highest two-direction
transfer among informative features.  It measures the achromaticity of the two
brightest peaks, exactly the property lensing predicts and simulation
differences should not create.

## Named-feature findings

- **`peak_pair_sed_corr`** (multi-peak consistency): AUC 0.727, transfer 0.745 /
  0.710, importance 0.012.  **Transferable physical signal.**
- **Relative half-light radii** (`*_half_light_radius_rel`): weak univariate
  discriminators (AUC 0.29-0.39, i.e. smaller relative radius for lenses) but
  direction-consistent with transfer 0.59-0.68.  Moderately transferable.
- **Radial light fractions** (`*_radial_frac_2`): strong in D1 (AUC 0.71-0.83)
  but much weaker in D2 (0.58-0.61).  The morphology measurement itself is
  pipeline-sensitive, although its direction transfers (0.58-0.83).
- **Multi-peak flux consistency** (`peak_pair_logratio_std` / `_range`): AUC
  0.58, transfer only 0.54-0.61.  Flux-ratio consistency transfers worse than
  peak *geometry* and SED correlation.
- **Asymmetry** (`g/r/y_asymmetry`): lens images are less asymmetric
  (AUC < 0.5), and this direction transfers in both directions (0.66-0.83).
- **Background/noise** (`y_background`, `*_noise`): `y_background` has KS 0.658
  (the most pipeline-separated feature measured) and transfer 0.52-0.72;
  noise features are near chance.  **Simulation-dependent.**

## Simulation-dependent features with high in-distribution importance

These look important in `MIXED` but reverse or collapse on the other pipeline:

| Feature | Group | MIXED importance | Transfer D1→D2 | Transfer D2→D1 |
|---|---|---|---|---|
| `color_ratio_i_z` | multi_band_relative | 0.0063 | 0.463 | 0.307 |
| `g_centroid_offset_rel` | shape | 0.0060 | 0.339 | 0.453 |
| `color_ratio_z_y` | multi_band_relative | 0.0060 | 0.474 | 0.392 |
| `color_ratio_g_r` | multi_band_relative | 0.0034 | 0.492 | 0.266 |
| `color_ratio_r_i` | multi_band_relative | 0.0022 | 0.491 | 0.430 |

All four relative band ratios are direction-inconsistent between D1 and D2.
They are useful in-distribution, but their apparent physical meaning does not
survive the simulation change - the most important caution for interpreting the
model.

## Overall counts

- **33 / 115** features have transfer below 0.5 (chance or reversed) on at least
  one target.
- **32 / 115** have an inconsistent lens/non-lens direction between D1 and D2.
- Direction inconsistency is concentrated in `shape_morphology` (22 features)
  and `multi_band_relative` (4 of 4).

## What this means

Transferable evidence comes from **achromatic multi-peak geometry and
consistency** (`peak_pair_sed_corr`, `peak_count`, `peak_pair_flux_ratio`) and
from **asymmetry**.  Brightness, background/noise, and the relative band ratios
are the simulation-dependent part: they can dominate in-distribution
importance while losing their meaning across pipelines.  This is why the
physics-core subset (which excludes brightness and background/noise) is the best
transfer model in `D1_TO_D2`, while the full set wins in `D2_TO_D1`.

## Artifact-risk check (domain sensitivity vs lens importance)

Across the 115 features the Spearman correlation between permutation
importance and pipeline KS is **-0.085**: the model does not preferentially
rely on the most pipeline-separable features overall.  A handful of
high-importance features are nevertheless unreliable on the target because
their lens/non-lens direction reverses, even when their marginal distributions
barely differ:

| Feature | Importance | KS | Transfer D1→D2 | Transfer D2→D1 |
|---|---|---|---|---|
| `color_ratio_i_z` | 0.0063 | 0.199 | 0.463 | 0.307 |
| `g_centroid_offset_rel` | 0.0060 | 0.053 | 0.339 | 0.453 |
| `color_ratio_z_y` | 0.0060 | 0.167 | 0.474 | 0.392 |
| `peak1_dist_center` | 0.0046 | 0.147 | 0.494 | 0.459 |
| `color_ratio_g_r` | 0.0034 | 0.368 | 0.492 | 0.266 |

`g_centroid_offset_rel` illustrates the key caution: its D1/D2 KS is only
0.053, yet its directed AUC drops to 0.34/0.45.  A feature can look
domain-invariant marginally and still lose its meaning conditionally.  By
contrast the highest-importance transferable features (`peak_pair_sed_corr`
0.745/0.710, `peak_count` 0.740/0.682, `g_asymmetry` 0.660/0.683,
`r_radial_frac_2` 0.608/0.777) stay above chance in both directions.
SHAP was not available in the environment; permutation importance is used
instead.
