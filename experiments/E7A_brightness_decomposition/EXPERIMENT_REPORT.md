# E7A: Brightness feature decomposition

## Objective and fixed design

E5 found that the E1 v1 brightness/intensity group retained more cross-pipeline signal than other isolated groups. E7A separates its four existing measurement families without redefining any feature:

| Representation | E1 v1 columns | Count |
|---|---|---:|
| Peak SNR | `g/r/i/z/y_peak_snr` | 5 |
| Positive intensity | `g/r/i/z/y_positive_sum` | 5 |
| Small aperture | `g/r/i/z/y_central_aperture_r2` | 5 |
| Large aperture | `g/r/i/z/y_central_aperture_r5` | 5 |
| Peak + positive | union of the first two | 10 |
| Small + large aperture | union of aperture families | 10 |
| All brightness | all four families | 20 |
| All 56 reference | frozen complete E1 schema | 56 |

The frozen E1 v1 table was used throughout. Exact E4 partition identifiers were reused from:

- `experiments/E4_cross_domain/outputs_v1/splits/SLSim_to_SIMCT.csv`
- `experiments/E4_cross_domain/outputs_v1/splits/SIMCT_to_SLSim.csv`

For each direction, 1,600 source objects trained the model, 400 source objects provided source-domain validation, and all 2,000 opposite-pipeline objects formed the untouched target test. Extra Trees and Histogram Gradient Boosting use the fixed E4 configurations; no hyperparameter, feature, or operating threshold was selected from target results.

## Results

### SLSim -> SIMCT

| Representation | ET ROC-AUC (95% CI) | HGB ROC-AUC (95% CI) | ET AP | HGB AP |
|---|---:|---:|---:|---:|
| Peak SNR | 0.622 (0.599-0.645) | **0.649 (0.625-0.672)** | 0.592 | 0.621 |
| Positive intensity | 0.543 (0.519-0.569) | 0.607 (0.583-0.632) | 0.536 | 0.631 |
| Small aperture | 0.432 (0.409-0.457) | 0.407 (0.384-0.432) | 0.436 | 0.421 |
| Large aperture | 0.462 (0.437-0.484) | 0.463 (0.440-0.487) | 0.449 | 0.450 |
| Peak + positive | 0.621 (0.595-0.643) | 0.637 (0.613-0.662) | 0.630 | 0.628 |
| Small + large aperture | 0.440 (0.414-0.463) | 0.467 (0.442-0.489) | 0.461 | 0.469 |
| All brightness | 0.531 (0.505-0.554) | 0.572 (0.548-0.595) | 0.547 | 0.556 |
| All 56 reference | 0.500 (0.474-0.524) | 0.417 (0.393-0.443) | 0.500 | 0.476 |

### SIMCT -> SLSim

| Representation | ET ROC-AUC (95% CI) | HGB ROC-AUC (95% CI) | ET AP | HGB AP |
|---|---:|---:|---:|---:|
| Peak SNR | 0.544 (0.517-0.567) | 0.529 (0.503-0.553) | 0.507 | 0.501 |
| Positive intensity | 0.494 (0.466-0.519) | 0.507 (0.480-0.532) | 0.479 | 0.502 |
| Small aperture | **0.607 (0.582-0.631)** | 0.595 (0.570-0.620) | 0.537 | 0.543 |
| Large aperture | 0.544 (0.516-0.572) | 0.542 (0.512-0.568) | 0.498 | 0.524 |
| Peak + positive | 0.532 (0.507-0.558) | 0.551 (0.526-0.574) | 0.523 | 0.540 |
| Small + large aperture | 0.589 (0.562-0.616) | 0.581 (0.553-0.606) | 0.548 | 0.584 |
| All brightness | 0.562 (0.536-0.587) | 0.593 (0.570-0.618) | 0.562 | 0.605 |
| All 56 reference | 0.480 (0.455-0.506) | 0.466 (0.441-0.493) | 0.491 | 0.499 |

Bootstrap intervals are 500 nonparametric resamples of the fixed target prediction sets. The complete ROC-AUC and AP interval table is in [results.csv](outputs_v1/results.csv), and provenance/configuration details are in [metrics.json](outputs_v1/metrics.json).

## Source-domain validation

All brightness representations classify well inside their source pipeline. Examples: on SLSim validation, all brightness reaches ROC-AUC 0.967/0.969 (ET/HGB); on SIMCT validation it reaches 0.918/0.923. These values establish source fit only; they do not validate transfer. The full source-validation table is in [results.csv](outputs_v1/results.csv).

## Interpretation

There is real directional structure rather than one universally transferable brightness measurement:

- From SLSim to SIMCT, peak SNR is strongest. Its HGB ROC-AUC interval, 0.625-0.672, is above chance. Positive intensity also retains above-chance HGB signal.
- From SIMCT to SLSim, small fixed-pixel aperture sums are strongest. Their ROC-AUC intervals are above chance in both models.
- Small apertures are below chance in the opposite direction, while peak SNR is only weakly above chance in reverse. This asymmetry is scientifically important: it suggests measurement behaviour depends on the source simulation's morphology, centring, PSF/noise, or injection convention.
- Combining measurements does not reliably improve transfer. Adding aperture measures can dilute the SLSim->SIMCT peak signal, while combining both apertures helps in the reverse direction.

The observed differences are practically large relative to the all-56 reference, but this is an eight-representation exploratory comparison. The bootstrap intervals quantify each score, not paired differences between feature sets, and no multiple-comparison correction was applied. Therefore the experiment does not establish a permanently preferred subset or prove a physical mechanism.

## Artefacts

- [Complete results](outputs_v1/results.csv)
- [Metrics, feature lists, split references, hashes, and bootstrap settings](outputs_v1/metrics.json)
- [Cross-domain ROC-AUC plot](outputs_v1/plots/cross_domain_roc_auc.png)
- [Cross-domain AP plot](outputs_v1/plots/cross_domain_average_precision.png)
- [Source validation plot](outputs_v1/plots/source_validation_roc_auc.png)

## Recommended next experiment

Predeclare a confirmatory comparison of `peak_snr_only`, `small_aperture_only`, `all_brightness_features`, and `all_56_reference` using paired bootstrap differences on the same E4 target predictions. Do not select one representation based only on this exploratory result. Next, inspect cross-pipeline distributions of these specific measurements before considering normalisation or calibration changes.
