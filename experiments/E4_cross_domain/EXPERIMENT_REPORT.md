# E4: Cross-pipeline generalisation

## Question and fixed protocol

Can a classical classifier trained on features from one simulation pipeline identify lensed AGN in the other pipeline?

This experiment uses the frozen `data/processed/e1_features.parquet` (E1 v1) and the 56-column E1 schema unchanged. The predeclared configuration is [config.json](config.json); the executed copy, provenance, schema hash, input hashes, package versions, and full results are in [outputs_v1/metrics.json](outputs_v1/metrics.json).

For each direction, 2,000 source-pipeline objects were split into 1,600 training and 400 source-validation objects, stratified by lens label. All 2,000 objects in the opposite pipeline were the target test set. Split manifests contain every object ID; there are no source-train/source-validation/target overlaps.

Models were frozen before either target result was inspected:

- Extra Trees: 400 trees, `min_samples_leaf=2`, `max_features=sqrt`, balanced classes.
- Histogram Gradient Boosting: learning rate 0.06, 15 leaf nodes, L2 regularisation 1.0, **fixed 285 iterations**, no early stopping.

The default operating threshold is 0.5. An alternative threshold maximising source-validation recall at source-validation precision >=0.90 was selected independently for each source/model and frozen before target scoring. No target labels were used in fitting, model selection, or threshold selection.

## Main results: threshold-free target-domain metrics

95% intervals are 500-replicate nonparametric bootstrap intervals on the 2,000-object target prediction set.

| Train -> target | Model | ROC-AUC (95% CI) | AP (95% CI) |
|---|---|---:|---:|
| SLSim -> SIMCT | Extra Trees | 0.500 (0.473–0.524) | 0.500 (0.471–0.527) |
| SLSim -> SIMCT | Hist. Gradient Boosting | 0.417 (0.393–0.443) | 0.476 (0.446–0.507) |
| SIMCT -> SLSim | Extra Trees | 0.481 (0.456–0.505) | 0.491 (0.465–0.521) |
| SIMCT -> SLSim | Hist. Gradient Boosting | 0.466 (0.441–0.491) | 0.499 (0.468–0.528) |

All target-domain confidence intervals include or lie below chance-level discrimination. The difference from the E2/E3 mixed random-split scores (ROC-AUC 0.940/0.951; AP 0.921/0.937) is therefore not a small degradation: it is a failure of transfer between the two simulated domains.

## Source-only random-split baselines

The source validation partitions are the requested pipeline-specific random-split checks. These are not cross-domain tests, but establish that the fixed model configurations can classify within each source domain.

| Source pipeline | Model | Source-validation ROC-AUC | Source-validation AP |
|---|---|---:|---:|
| SLSim | Extra Trees | 0.978 | 0.966 |
| SLSim | Hist. Gradient Boosting | 0.989 | 0.987 |
| SIMCT | Extra Trees | 0.933 | 0.895 |
| SIMCT | Hist. Gradient Boosting | 0.936 | 0.905 |

Thus the transfer failure is not explained by either model being unable to fit its source pipeline. These values should not be compared as directly as a common held-out split because their source validation sets are different domains and use only 400 objects each.

## Operating thresholds and target-domain classification

| Train -> target | Model | Source-selected threshold | Target precision / recall / F1 at 0.5 | Target precision / recall / F1 at source-selected threshold |
|---|---|---:|---:|---:|
| SLSim -> SIMCT | Extra Trees | 0.425 | 0.491 / 0.788 / 0.605 | 0.493 / 0.863 / 0.628 |
| SLSim -> SIMCT | Hist. Gradient Boosting | 0.056 | 0.452 / 0.696 / 0.548 | 0.480 / 0.875 / 0.620 |
| SIMCT -> SLSim | Extra Trees | 0.862 | 0.497 / 0.454 / 0.475 | 0.479 / 0.046 / 0.084 |
| SIMCT -> SLSim | Hist. Gradient Boosting | 0.945 | 0.466 / 0.443 / 0.454 | 0.517 / 0.194 / 0.282 |

Every alternative threshold met the >=0.90 precision target **on its source validation set**, but none preserves that target-domain precision criterion. This is expected under the observed calibration/domain shift and confirms that a source-only probability threshold is not portable here.

The four target-domain confusion matrices at each source-selected threshold are saved under [outputs_v1/plots](outputs_v1/plots). The detailed default and selected-threshold confusion matrices and recall-at-90%-precision values are in [metrics.json](outputs_v1/metrics.json).

## Domain-artifact diagnostics

### Pipeline discriminability

An Extra Trees classifier using the same 56 E1 features predicted pipeline identity (SIMCT vs SLSim) at five-fold ROC-AUC **0.987 +/- 0.004**. This reproduces the earlier diagnostic. The feature representation contains strong simulation-pipeline information.

### Background/noise-only ablation

Using only the ten `*_background` and `*_noise_mad` features gives target ROC-AUCs of 0.365/0.375 for SLSim -> SIMCT and 0.222/0.362 for SIMCT -> SLSim (Extra Trees/boosting). These features alone transfer badly and can be anti-correlated with the target-domain lens label. They are not the only source of transfer failure—full E1 remains near chance—but they are clear candidates for simulation-style shortcuts.

The distribution comparison is saved as [background_noise_distributions.png](outputs_v1/plots/background_noise_distributions.png). It must be read as a diagnostic, not evidence that these statistics are physically calibrated sky/noise measurements.

## Visual outputs and artefacts

- [ROC curves](outputs_v1/plots/cross_domain_roc.png) and [precision-recall curves](outputs_v1/plots/cross_domain_pr.png)
- [Mixed-domain versus cross-domain chart](outputs_v1/plots/performance_comparison.png)
- Four target-domain confusion matrices in [outputs_v1/plots](outputs_v1/plots)
- Per-direction split manifests in [outputs_v1/splits](outputs_v1/splits)
- Source-validation and target-test predictions in [outputs_v1/predictions](outputs_v1/predictions)
- Frozen E4 models in [outputs_v1/models](outputs_v1/models)

`outputs/` is an incomplete failed run caused by a Tk plotting backend teardown in a background process. It was not used for results. The successful, non-interactive `Agg`-backend run is exclusively `outputs_v1/`.

## Scientific interpretation

The current classical pipeline does **not** demonstrate cross-pipeline lens recognition. The large mixed-domain random-split scores likely benefit substantially from pipeline-specific image-generation, background, noise, morphology, PSF, centring, or injection conventions. This conclusion is strengthened by: (1) high within-pipeline validation, (2) near-chance cross-domain ranking, and (3) near-perfect pipeline classification from the same features.

This does not establish which individual simulation convention causes failure, nor prove that all E1 measurements are scientifically unhelpful. It establishes that the current feature/model combination is not domain-robust enough for a cross-pipeline claim.

## Recommended next experiment

Run a preregistered E4 follow-up ablation, still without touching E1 v1: compare morphology/geometry-only features against versions excluding all `background`, `noise_mad`, and raw positive/aperture-sum features, in both transfer directions. Select the single feature family using source-only validation and report both directions unchanged. Then conduct per-band ablations. This identifies whether any feature family retains cross-domain signal before introducing domain adaptation or a CNN.
