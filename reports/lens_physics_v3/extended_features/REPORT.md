# Extended Invariant Features (115 + 5)

**Date:** 2026-12-23
**Modules:** [`src/lensed_agn/lens_features_v2.py`](../../../src/lensed_agn/lens_features_v2.py), [`scripts/extract_lens_features_v2.py`](../../../scripts/extract_lens_features_v2.py)
**Benchmark:** [`scripts/train_lens_extended_v3.py`](../../../scripts/train_lens_extended_v3.py)
**Tests:** [`tests/test_lens_features_v2.py`](../../../tests/test_lens_features_v2.py) (10 passed)
**Artifacts:** `extended_summary.csv`, `extended_paired_deltas.csv`, `extended_permutation_importance.csv`, `extended_results.json`
**Model:** the same HistGradientBoosting configuration and seed for both sets; 500 bootstrap resamples.

## 1. New features

All are calibration-free and aimed at achromatic/ring structure:

| Feature | Definition |
|---|---|
| `peak_pair_sed_slope` | slope of the peak-pair log flux ratio across bands; achromatic lensing predicts 0 |
| `peak2_band_detection_frac` | fraction of bands where the second image patch is > 3 sigma |
| `ring_frac_mid` | fraction of r <= 12 light in the 4 < r < 7 annulus (arc/ring proxy) |
| `color_radial_gradient` | inner-minus-outer colour, averaged over adjacent band pairs |
| `peak_pair_einstein_proxy` | peak separation / mean half-light radius |

The frozen 115-feature schema is unchanged; the new table is joined by object ID.

## 2. Results (ROC-AUC)

| Feature set | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| base 115 | 0.9806 | **0.7446** | 0.8946 |
| extended 120 | **0.9809** | 0.7388 | **0.8965** |
| paired ΔAUC | +0.0002 (CI −0.0001..+0.0005) | **−0.0058** (−0.0080..−0.0034) | **+0.0019** (+0.0008..+0.0031) |

Permutation importance on MIXED (AUC drop, 5,000 objects, 3 repeats):
`ring_frac_mid` 0.0018, `peak_pair_einstein_proxy` 0.0009,
`peak_pair_sed_slope` 0.0005, `color_radial_gradient` 0.0002,
`peak2_band_detection_frac` ~0.

## 3. Interpretation

The five physically motivated features are essentially neutral: a negligible
in-distribution gain, a small but significant loss in `D1_TO_D2`, and a small
significant gain in `D2_TO_D1`.  Two of them are used by the model
(`ring_frac_mid`, `peak_pair_einstein_proxy`), but not enough to matter.

This is an informative saturation result: after the large gain of the 115
physics-informed features over E1, further hand-crafted invariant features do
not move the benchmark.  Improvement has to come from representation learning,
domain randomisation, or more realistic data - not from more features of the
same kind.

## 4. Limitations

- Single HistGB configuration and seed; the deltas are tiny and could be
  model-specific.
- `ring_frac_mid` and `color_radial_gradient` depend on the radial masks fixed
  for 41x41 cutouts.
- The new features were validated only on complete five-band objects.
