# E6: Multi-band ablation

## Hypothesis and design

Different LSST bands may carry unequal within-domain predictive signal and unequal domain shift. E6 uses only the 50 per-band E1 v1 features: ten measurements per included band. The six five-band stack/geometry features are excluded from every E6 condition; reduced-band stacks were not constructed because that would define a new extractor version.

The exact E4 split IDs and model configurations were reused. See [metadata.json](outputs_v1/metadata.json) and [results.csv](outputs_v1/results.csv). Scores are threshold-free ROC-AUC/AP; no target-domain tuning occurred.

## Mixed-domain validation ROC-AUC

| Feature subset | Extra Trees | Hist. Gradient Boosting |
|---|---:|---:|
| g only | 0.894 | 0.899 |
| r only | 0.897 | 0.906 |
| i only | 0.901 | 0.907 |
| z only | 0.901 | 0.904 |
| y only | 0.903 | 0.901 |
| All five per-band | 0.941 | 0.962 |
| All except g | 0.938 | 0.950 |
| All except r | 0.940 | 0.960 |
| All except i | 0.940 | 0.958 |
| All except z | 0.939 | 0.952 |
| All except y | 0.934 | 0.954 |

All single bands retain meaningful mixed-domain signal, while combining bands is substantially stronger. The small mixed-domain losses from leaving out individual bands should not be treated as causal band rankings.

## Cross-domain ROC-AUC

| Subset | ET SLSim->SIMCT | ET SIMCT->SLSim | HGB SLSim->SIMCT | HGB SIMCT->SLSim |
|---|---:|---:|---:|---:|
| g only | 0.395 | 0.488 | 0.520 | 0.494 |
| r only | 0.535 | 0.461 | 0.558 | 0.452 |
| i only | 0.539 | 0.406 | 0.581 | 0.400 |
| z only | 0.393 | 0.355 | 0.480 | 0.374 |
| y only | 0.433 | 0.338 | 0.446 | 0.379 |
| All five per-band | 0.500 | 0.482 | 0.415 | 0.496 |
| All except y | 0.563 | 0.466 | 0.580 | 0.488 |

The remaining leave-one-band rows are in [results.csv](outputs_v1/results.csv). The direction-dependent pattern matters: r/i appear somewhat informative for SLSim->SIMCT, but do not transfer in reverse. Removing y helps SLSim->SIMCT, yet it does not solve the opposite direction. These are ablation observations, not robust evidence that a band should be dropped.

Plots: [mixed ROC-AUC](outputs_v1/plots/mixed_roc_auc.png), [mixed AP](outputs_v1/plots/mixed_average_precision.png), and [cross-domain ROC-AUC](outputs_v1/plots/cross_domain_roc_auc.png).

## Importance stability

The same validation-only five-repeat permutation-importance procedure used in E5 is saved in [permutation_importance.csv](outputs_v1/permutation_importance.csv). E6 duplicates the all-feature importance analysis deliberately; it does not use cross-domain test importance to choose bands. Pipeline-specific importance remains unstable, reinforcing that single-band results should not be aggressively optimised.

## Limitations and next experiment

E6 does not model physical colour, matched-aperture photometry, or a reduced-band detection stack; none is justified by the current uncalibrated FITS metadata. It also does not attach bootstrap intervals to every exploratory ablation comparison. The next useful experiment is a preregistered brightness-only / r+i subset comparison with bootstrap intervals on the same E4 partitions, before any permanent band selection or new feature extractor is introduced.
