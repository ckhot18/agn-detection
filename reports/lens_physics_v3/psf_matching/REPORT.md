# Matched-PSF Intervention

**Date:** 2026-12-23
**Script:** [`scripts/run_psf_matching_v3.py`](../../../scripts/run_psf_matching_v3.py)
**Tests:** [`tests/test_run_psf_matching_v3.py`](../../../tests/test_run_psf_matching_v3.py) (9 passed)
**Artifacts:** `psf_sigma_estimates.csv`, `psf_matching_summary.csv`, `psf_matching_paired_deltas.csv`, `psf_matching_results.json`
**Model:** frozen `lens_115` HistGB, `splits_v3.json`.

## 1. Question

The single-property interventions (background, noise, fixed blur, brightness) did
not close the cross-pipeline gap.  The remaining physically motivated axis is
the effective PSF.  If the pipelines differ mainly in image sharpness, matching
it should both reduce pipeline separability and improve transfer.

## 2. Method

The PSF width is estimated from the images alone: for each object the brightest
peak on the mean S/N image is treated as a point-like AGN image, and the
intensity-weighted second moment of a window around it gives a per-axis
Gaussian `sigma`.  Per-band medians over high-S/N objects give the pipeline
estimate.  The sharper pipeline is then blurred with
`sigma_match = sqrt(sigma_target^2 - sigma_source^2)` per band.  Sharpening is
not attempted, so one direction is a no-op.  Features are re-extracted and the
frozen model is evaluated on the intervened subset with a paired stratified
bootstrap.

## 3. Results

Estimated PSF sigma (pixels, median over the MIXED training objects):

| Band | D1 | D2 |
|---|---|---|
| g | 3.00 | 3.51 |
| r | 2.98 | 3.52 |
| i | 3.01 | 3.53 |
| z | 3.18 | 3.58 |
| y | 3.38 | 3.61 |

D2 is broader in every band, so only D1 can be matched (to D2).

| Setting | Test pipeline | Arm | AUC | Pipeline-probe AUC |
|---|---|---|---|---|
| MIXED | D1 | none | 0.9948 | 0.9845 |
| MIXED | D1 | match D1→D2 PSF | 0.9511 | 0.9869 |
| MIXED | D2 | none / match (no-op) | 0.9564 | - |
| D1_TO_D2 | D2 | none / match (no-op) | 0.7446 | - |
| D2_TO_D1 | D1 | none | 0.8948 | - |
| D2_TO_D1 | D1 | match D1→D2 PSF | 0.7038 | - |

Paired AUC deltas (95% bootstrap CI, 500 resamples):

| Setting | Comparison | ΔAUC | CI |
|---|---|---|---|
| MIXED (D1) | matched − none | **−0.0437** | −0.0475..−0.0399 |
| D2_TO_D1 (D1) | matched − none | **−0.1911** | −0.2018..−0.1818 |

## 4. Interpretation

**Negative result, and an informative one.** Matching the PSF does not reduce
pipeline separability at all (`0.9845 -> 0.9869` on the feature probe) and
significantly *hurts* lens detection in both settings where it can be applied
(`-0.044` in-domain on D1, `-0.191` on the transfer target).  The PSF difference
between pipelines is real, but it is not the fingerprint that drives the domain
gap, and removing it destroys high-frequency lens morphology along with the
style difference.  This is consistent with the feature evidence that the shift
is distributed across many measurements rather than any single nuisance
property.

## 5. Limitations

- The PSF estimate includes source extent and truncation bias; it is a relative
  proxy, not a PSF model fit.  The matching kernel is therefore approximate.
- Only one direction is testable because deconvolution (sharpening) is not
  attempted; D1 is sharper in every band.
- The blur removes genuine small-scale lens structure, so the AUC drop is a
  joint effect of style removal and signal loss, not style removal alone.
- Single seed for the CNN was not involved here; the frozen model is the
  five-seed-validated feature model.
