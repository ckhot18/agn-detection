# E5: Feature-group ablation

## Hypothesis and design

The frozen E1 v1 table may contain both lens-relevant image structure and pipeline-specific simulator cues. E5 measures which defined groups support within/mixed-domain discrimination and whether any group transfers across SLSim and SIMCT.

No E1 feature was recomputed or renamed. The three fixed E4 partitions were reused exactly:

- mixed validation: 3,200 E4 source-training objects from both pipelines -> 800 combined E4 source-validation objects;
- SLSim -> SIMCT: 1,600 SLSim source-train -> all 2,000 SIMCT objects;
- SIMCT -> SLSim: 1,600 SIMCT source-train -> all 2,000 SLSim objects.

The code, fixed configurations, split references, input hash, schema hash, Git SHA, and environment are stored in [metadata.json](outputs_v1/metadata.json). Full numeric results are in [results.csv](outputs_v1/results.csv); all metrics are threshold-free ROC-AUC and AP so no target-domain threshold was selected.

## Feature groups inspected from E1 implementation

| Group | Exact members | Count |
|---|---|---:|
| Background/noise | `*_background`, `*_noise_mad` | 10 |
| Brightness/intensity | `*_peak_snr`, `*_positive_sum`, `*_central_aperture_r2`, `*_central_aperture_r5` | 20 |
| Morphology/shape | `*_ellipticity`, `*_radial_rms` | 10 |
| Centroid/position | `*_centroid_y_offset`, `*_centroid_x_offset` | 10 |
| Peak/geometry | six stack features | 6 |

`all_except_geometry` and `per_band_50_no_stack` are intentionally both included: in E1 v1 they contain the same 50 per-band columns. They provide a requested-label cross-check, not independent evidence.

## Results

### Mixed-domain validation ROC-AUC

| Feature set | Extra Trees | Hist. Gradient Boosting |
|---|---:|---:|
| All 56 | 0.940 | 0.961 |
| Background/noise | 0.922 | 0.915 |
| Brightness/intensity | 0.924 | 0.933 |
| Morphology/shape | 0.855 | 0.851 |
| Centroid/position | 0.682 | 0.678 |
| Peak/geometry | 0.790 | 0.795 |
| Morphology + geometry | 0.906 | 0.899 |
| All except background/noise | 0.923 | 0.941 |
| All except geometry / per-band 50 | 0.941 | 0.962 |

### Cross-domain ROC-AUC

| Feature set | ET SLSim->SIMCT | ET SIMCT->SLSim | HGB SLSim->SIMCT | HGB SIMCT->SLSim |
|---|---:|---:|---:|---:|
| All 56 | 0.500 | 0.480 | 0.417 | 0.466 |
| Background/noise | 0.366 | 0.222 | 0.375 | 0.362 |
| Brightness/intensity | 0.540 | 0.555 | 0.572 | 0.593 |
| Morphology/shape | 0.441 | 0.432 | 0.464 | 0.446 |
| Centroid/position | 0.248 | 0.375 | 0.305 | 0.369 |
| Peak/geometry | 0.399 | 0.410 | 0.434 | 0.425 |
| Morphology + geometry | 0.482 | 0.447 | 0.546 | 0.431 |
| All except background/noise | 0.512 | 0.483 | 0.535 | 0.477 |

Plots: [mixed ROC-AUC](outputs_v1/plots/mixed_roc_auc.png), [mixed AP](outputs_v1/plots/mixed_average_precision.png), and [cross-domain ROC-AUC](outputs_v1/plots/cross_domain_roc_auc.png).

## Permutation importance

Repeated permutation importance was calculated only on held-out validation partitions, never training or cross-domain target sets. Five permutations were used per feature, reporting ROC-AUC and AP changes plus repeat standard deviations in [permutation_importance.csv](outputs_v1/permutation_importance.csv). These standard deviations are uncertainty estimates for the repeated permutation procedure; they are not population confidence intervals.

Stability differs substantially by source pipeline. For ROC-AUC, the strongest mixed/SLSim validation signal includes `y_noise_mad` (HGB SLSim mean drop 0.264 +/- 0.018), while SIMCT validation is led by `g_radial_rms` and `g_positive_sum` (HGB mean drops 0.022 +/- 0.006 and 0.019 +/- 0.007). This is evidence of feature-importance instability across domains, not a basis for removal.

## Interpretation and limitations

Background/noise and brightness groups both look very strong in mixed validation, but background/noise-only transfer is consistently poor. Brightness/intensity is the only isolated group with modestly above-chance transfer in both directions (especially HGB: 0.572 and 0.593), but this is exploratory: no confidence interval is reported for every ablation score, and the group contains image statistics rather than calibrated photometry.

Removing background/noise modestly improves SLSim->SIMCT but does not solve SIMCT->SLSim. Removing geometry changes little in mixed validation and does not repair transfer. Therefore E5 does **not** justify automatic feature removal or a claim that any group is domain-invariant.

## Recommended next experiment

Predeclare an E4 follow-up using the brightness/intensity group as a candidate representation, then obtain bootstrap intervals and compare it to all-56 on both fixed directions. Separately examine distribution shift and calibration for that group before considering reweighting or domain adaptation.
