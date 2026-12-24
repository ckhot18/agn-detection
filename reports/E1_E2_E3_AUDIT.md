# Independent audit: E1, E2, and E3

> **Historical note:** this audit covers the early 4,000-object `raw_v1`
> E1/E2/E3 baseline (800-object test split).  Current `raw_v3` findings are in
> [`../README.md`](../README.md), [`EVIDENCE_SYNTHESIS.md`](EVIDENCE_SYNTHESIS.md),
> and [`lens_physics_v3/LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md).

**Scope.** Read-only code and artefact audit completed on 2026-12-12. No model, feature, or source-code file was changed for this review. Line references below refer to the files as audited. Diagnostic commands only read existing data/models; they did not overwrite the saved baselines.

## Executive conclusion

The baselines are runnable and the critical direct metadata leakage safeguard works: the existing E1 table has exactly one row per object, and E2/E3 exclude `object_id`, `target`, and `pipeline` from `X`. The 800-object test partition is disjoint from the 3,200-object development partition.

The principal methodological risk is **domain artefacts**. A five-fold Extra Trees diagnostic predicted `SIMCT` versus `SLSim` from the current E1 feature table at ROC-AUC **0.986 +/- 0.004**. This does not prove target-label leakage (classes are balanced inside both pipelines), but it does mean random mixed-pipeline validation can reward simulator-specific rules. The current scores must remain labelled *internal mixed-domain baselines*.

## E1 feature definitions

Let \(I_b(y,x)\) be one band image and let \(F\) be its finite pixels. For each band \(b \in \{g,r,i,z,y\}\), [features.py:26-35](../src/lensed_agn/features.py#L26-L35) defines

- background \(m_b=\operatorname{median}(F)\);
- noise scale \(s_b=1.4826\operatorname{median}_{p\in F}|p-m_b|\), with standard deviation fallback, and finally `1e-6`;
- residual \(R_b=I_b-m_b\), with `NaN` converted to zero;
- standardised image \(Z_b=R_b/s_b\).

The ten per-band features are defined at [features.py:79-91](../src/lensed_agn/features.py#L79-L91), yielding 50 total:

| Feature | Mathematical definition | Audit status |
|---|---|---|
| `background` | \(m_b\) | Potential problem — valid robust location statistic, but it is also a strong pipeline/style feature. It is not a physically calibrated sky estimate. |
| `noise_mad` | \(s_b\) | Potential problem — valid robust scatter estimate, but includes source structure and is not an independent noise-map uncertainty. |
| `peak_snr` | \(\max_{yx} Z_b(y,x)\) | Confirmed correct as a maximum *MAD-standardised residual*, not a likelihood-ratio or calibrated source S/N. |
| `positive_sum` | \(\sum_{yx}\max(R_b(y,x),0)\) | Potential problem — deterministic and finite on current data, but explicitly discards negative residuals and varies with cutout/background construction. |
| `central_aperture_r2/r5` | \(\sum_{(y-c_y)^2+(x-c_x)^2\le r^2} R_b(y,x)\), \(r=2,5\), centre \((20,20)\) for 41x41 | Confirmed correct fixed-pixel aperture arithmetic. Potential problem scientifically: no local background annulus, PSF/aperture correction, or WCS scale; do not call it calibrated aperture flux. |
| `centroid_y/x_offset` | for \(w=\max(R_b,0)\), \(\bar y=\sum wy/\sum w\), \(\bar x=\sum wx/\sum w\), report \(\bar y-20,\bar x-20\) | Confirmed correct positive-residual intensity centroid. Potential problem if noise/extended emission drives the centroid. |
| `radial_rms` | \(\sqrt{I_{yy}+I_{xx}}\), where \(I_{yy}=\sum w(y-\bar y)^2/\sum w\), similarly \(I_{xx}\) | Confirmed correct 2-D RMS radius about the measured centroid. The name is slightly imprecise: it is a second-moment size, not a sampled radial profile. |
| `ellipticity` | \(\sqrt{(I_{yy}-I_{xx})^2+4I_{yx}^2}/(I_{yy}+I_{xx}+10^{-6})\) | Confirmed correct distortion-style second-moment ellipticity, normally in [0,1]. It is not PSF-corrected. |

If \(\sum w\le10^{-6}\), all four shape measurements are set to zero ([features.py:56-57](../src/lensed_agn/features.py#L56-L57)). This is a sensible finite fallback, but it conflates an empty/invalid band with a perfectly centred circular object.

### Multi-band peak features

[features.py:92-102](../src/lensed_agn/features.py#L92-L102) constructs \(Z_{\rm stack}=\frac15\sum_bZ_b\). Peaks are local maxima in a 5x5 `maximum_filter` window above 3, capped at the ten strongest ([features.py:38-44](../src/lensed_agn/features.py#L38-L44)). The six features are the maximum stack value, peak count, first/second peak height, closest peak-centre distance, and closest pair distance.

**Status: Potential problem.** Per-band division by \(s_b\) is a sensible equal-noise-scale normalisation. It does not, however, make `stack_peak_snr` a statistical S/N: if independent equal-variance standardised images were summed, the conventional coadd S/N would be \(\sum_b Z_b/\sqrt5\), not their mean. The existing feature is mathematically an *average standardised residual* and should be version-renamed rather than retrospectively changed.

### Does one band dominate the stack?

A deterministic, stratified 200-object diagnostic recomputed the stack from FITS inputs and inspected its maximum pixel. The largest positive per-band contribution had median share 0.346, 90th percentile 0.398, and maximum 0.848. The largest contributor was `r` in 118/200 objects, `i` in 62, `g` in 18, and `z` in 2.

**Status: Potential problem confirmed by data inspection.** Equal S/N-map averaging avoids raw-unit domination but does not ensure equal information contribution; `r` commonly dominates and a rare object can be almost single-band. This may be astrophysical colour behaviour, simulator behaviour, or both. It needs band-ablation and per-pipeline diagnostics before altering the stack.

## Leakage, splitting, and training audit

| Check | Evidence | Status |
|---|---|---|
| Filename/ID/label/pipeline excluded from `X` | E1 records metadata at [extract_e1_features.py:26-27](../scripts/extract_e1_features.py#L26-L27). Both model scripts define `METADATA` and exclude it in [E2:15,26](../scripts/train_e2_baseline.py#L15-L26) and [E3:24,42](../scripts/train_e3_gradient_boosting.py#L24-L42). | Confirmed correct for the audited feature table. |
| Future metadata safety | Exclusion is a deny-list, not an explicit numeric feature allow-list. A future metadata column with a new name could silently enter `X`. | Potential problem. |
| All five bands remain together | `load_complete_manifest` accepts only IDs with exactly one of each band ([manifest.py:16-18](../src/lensed_agn/manifest.py#L16-L18)); E1 emits one row/object ([extract:23-29](../scripts/extract_e1_features.py#L23-L29)); `train_test_split` acts on those rows. Diagnostic: 4,000 rows/4,000 unique IDs and train-test ID overlap=0. | Confirmed correct. |
| E2 test isolation | E2 creates train/test before `fit` and calls `fit` only on train ([E2:29-33](../scripts/train_e2_baseline.py#L29-L33)). | Confirmed correct in code. |
| E3 test isolation | E3 creates development/test first and calls `fit` only on development ([E3:46-61](../scripts/train_e3_gradient_boosting.py#L46-L61)). | Confirmed correct in code. |
| E3 early stopping | `early_stopping=True`, validation fraction 0.2, and seed are set ([E3:49-59](../scripts/train_e3_gradient_boosting.py#L49-L59)); the test partition is not involved. | Confirmed correct for isolation. Potential problem for comparability: early stopping withholds about 640 of 3,200 development objects, so E3's fitted model sees about 2,560 examples while E2 sees 3,200. It is not refit on all development data at the chosen iteration count. |
| Test used for selection | No code branch chooses hyperparameters, threshold, or early-stopping iteration from test metrics. Both use threshold 0.5 solely for point metrics ([evaluation.py:8](../src/lensed_agn/evaluation.py#L8)). | Unknown / requires experiment provenance. Static code is clean, but the repository has no immutable split manifest, config hash, git commit, or decision log tying hyperparameter decisions to a pre-test validation run. |

## Pipeline/data-generation artefacts

The current E1 table has background and MAD values among the strongest E2 impurity importances ([e2_feature_importance.csv](e2_feature_importance.csv)). The diagnostic pipeline classifier achieved ROC-AUC 0.986 +/- 0.004. Median backgrounds/noises differ by pipeline, for example `y_background` 0.10811 (SIMCT) vs 0.13809 (SLSim).

**Status: Potential problem confirmed by data inspection.** Every image-derived feature can encode simulator, PSF, noise, background, centring, or injection conventions. This is not a code leakage bug—the explicit `pipeline` column is excluded—but mixed-domain random validation cannot distinguish astrophysical learning from domain shortcuts. Cross-domain evaluation is required.

## Metric audit

- `roc_auc_score` is correctly used on continuous probabilities ([evaluation.py:13](../src/lensed_agn/evaluation.py#L13)). **Confirmed correct.**
- The value called `pr_auc` is `average_precision_score`, which is average precision (AP), a step-function precision-recall summary—not trapezoidal PR area. **Potential problem:** the calculation is correct, the label is ambiguous. Rename the *future* field to `average_precision` and retain historical `pr_auc` in old reports.
- Precision, recall, F1, and the confusion matrix correctly use probability >=0.5 ([evaluation.py:8,13](../src/lensed_agn/evaluation.py#L8-L13)). **Confirmed correct**, but 0.5 is a reporting threshold rather than a selected deployment threshold.
- Recall at 90% precision is correctly calculated as the largest recall among threshold-aligned precision values meeting the constraint; slicing `precision[:-1]` aligns it to `recall`/`thresholds` ([evaluation.py:9-12](../src/lensed_agn/evaluation.py#L9-L12)). **Confirmed correct.** **Potential problem:** no corresponding threshold, achievable precision, or count is saved, making it harder to apply later.

## E2 importance audit

`model.feature_importances_` at [E2:34](../scripts/train_e2_baseline.py#L34) is Extra Trees' mean impurity-decrease importance. **Confirmed correct as impurity-based importance; potential problem as scientific explanation.** It is biased toward continuous/high-variance and correlated features, and it spreads/redirects importance among correlated measurements.

Required independent analysis: compute repeated permutation importance using AP and ROC-AUC on a validation partition not used to choose the model, ideally also separately for SLSim and SIMCT. Do not use the final test partition to decide which features to keep. A final, frozen model may be described with test permutation importance only as post-hoc explanation, clearly labelled as such.

## Robustness, tests, and reproducibility

Only one smoke test exists ([tests/test_features.py:5-12](../tests/test_features.py#L5-L12)); `pytest` is not listed in [requirements.txt](../requirements.txt). Required tests are listed below.

1. **Confirmed bug — non-finite direct E1 input.** Calling `extract_features` with all-`inf` arrays produced overflow warnings and non-finite output. `read_image` protects current FITS execution by converting non-finite pixels to `NaN` ([fits_io.py:26-27](../src/lensed_agn/fits_io.py#L26-L27)), but public feature extraction itself is not stable for `inf` because [features.py:81](../src/lensed_agn/features.py#L81) uses default `nan_to_num`, which maps infinities to huge finite numbers. Add finite sanitisation at the E1 API boundary and tests for `NaN`, `+inf`, `-inf`, all-invalid, and constant images.
2. **Potential problem — missing-band/shape tests.** The implementation raises useful errors for band-set and inconsistent shape ([features.py:69-73](../src/lensed_agn/features.py#L69-L73)), but those important contract paths are untested. Add tests for omitted/extra bands, mismatched shapes, duplicate manifest band rows, and contradictory object targets.
3. **Potential problem — model input validation inconsistency.** E2 checks `isna` but not infinities ([E2:27-28](../scripts/train_e2_baseline.py#L27-L28)); E3 checks `isfinite` ([E3:43-44](../scripts/train_e3_gradient_boosting.py#L43-L44)). Use one shared finite-input validator.
4. **Potential problem — reproducibility record.** Seeds are saved, but split IDs, package versions, feature-column list/hash, input file checksum, command line, and git commit are not. A reorder of input rows changes seeded splitting. Persist a split manifest and run metadata. Verify repeatability by running in a temporary output directory and comparing IDs, predictions, and metrics.

## Scalability to 200,000 objects

The observed E1 extraction was about 37 seconds for 4,000 objects/20,000 FITS files. Linear extrapolation is about **31 minutes** for 200,000 objects/one million files, excluding storage/cache changes. This is only a rough estimate; file-open overhead and disk throughput can dominate.

- **E1:** [extract:22-32](../scripts/extract_e1_features.py#L22-L32) retains every row as a Python dictionary and then creates a DataFrame plus both Parquet and CSV. At 200,000 objects, raw 56 float64 features alone are about 90 MB, but Python dictionaries, DataFrame copies, metadata, and CSV can consume far more. **Potential problem:** not safely memory-bounded for an 8 GB device. Stream batches directly to Parquet, avoid default CSV output, and log per-file failures.
- **E2:** 200,000 x 56 numeric values are manageable as arrays, but 400 unrestricted Extra Trees can consume substantial RAM and runtime as node count grows. **Potential problem:** benchmark with a 10-20% subset and constrain `max_depth`/`max_samples` or tree count before full scale.
- **E3:** histogram boosting is generally more memory-friendly than 400 fully grown trees, but conversion via `to_numpy(dtype=float)` creates a dense copy ([E3:43](../scripts/train_e3_gradient_boosting.py#L43)). **Potential problem:** likely feasible, but must profile peak RSS and runtime on a representative subset.

## Required experiments before interpretation or further model selection

1. Train SLSim -> test SIMCT and SIMCT -> test SLSim, with fixed object-level split manifests.
2. Per-pipeline random-split baselines, reported separately from mixed-domain scores.
3. Band ablations: each individual band, all bands, and leave-one-band-out; repeat the peak-dominance diagnostic by pipeline and class.
4. Feature-set ablations: remove background/noise statistics; morphology/geometry only; photometry-like features only. Compare mixed and cross-domain AP.
5. Compare the existing mean-standardised stack with a properly named sum/SNR convention; preserve E1 v1 unchanged and write a new versioned feature file.
6. Train-only threshold selection (e.g., 90% precision) and one final frozen test evaluation; save the selected threshold.
7. Repeated permutation importance on validation, then inspect stability by domain/class.
8. Runtime/RSS benchmarks at 20k, 50k, and 200k objects before a full production run.

## Minimum necessary code changes — proposal only

Do **not** overwrite `e1_features.parquet`, `e2_experiment.json`, `e3_experiment.json`, or the saved models. Preserve them as `v1` baselines.

1. Add a shared feature-schema/finite validator; enforce `isfinite` in E2 as E3 already does. Sanitize or reject infinities in `extract_features` before any arithmetic.
2. Add the tests enumerated above and add `pytest` to a development requirements file.
3. Introduce a versioned configuration and explicit feature allow-list. Persist feature names/hash, train/test object IDs, package versions, source git SHA, and command line for every run.
4. For E3 v2, make an explicit train/validation/test split, choose `n_iter_` using train/validation only, then refit on all development objects for that fixed count before one test evaluation.
5. Add a separate permutation-importance script that accepts a frozen model and a pre-declared evaluation split; it must not modify model choice.
6. Make E1 batched/streaming for scale and make CSV export optional.

Original baseline reproduction remains:

```powershell
.venv\Scripts\python scripts\extract_e1_features.py
.venv\Scripts\python scripts\train_e2_baseline.py
.venv\Scripts\python scripts\train_e3_gradient_boosting.py
```

These commands reproduce the current code paths; exact historical binary artefacts additionally require the same package versions, input file ordering, and input data.
