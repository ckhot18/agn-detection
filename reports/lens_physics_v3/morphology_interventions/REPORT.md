# Morphology Interventions

**Date:** 2026-12-23
**Script:** [`scripts/run_morphology_interventions_v3.py`](../../../scripts/run_morphology_interventions_v3.py)
**Tests:** [`tests/test_run_morphology_interventions_v3.py`](../../../tests/test_run_morphology_interventions_v3.py) (10 passed)
**Artifacts:** `morphology_summary.csv`, `morphology_paired_deltas.csv`, `morphology_results.json`
**Model:** frozen `lens_115` HistGB; 4,000 test objects per setting (stratified cap), 500 bootstrap resamples.

## 1. Question

Does the model respond to lens morphology in a physically coherent way, or
does it exploit orientation and rendering artefacts?  Four morphology changes
are applied while the pipeline rendering stays fixed:

| Arm | Meaning | Physical expectation |
|---|---|---|
| `rot90` | 90-degree rotation | label and lens statistics invariant; AUC should not change |
| `peak2_scale_0.25` / `2.0` | change flux of the second image | response should track multi-image evidence consistently across pipelines |
| `peak_separation_0.75` / `1.25` | radial warp about the peak-pair midpoint | Einstein-radius proxy; a lensing-aware model should react monotonically |

## 2. Results (AUC, paired delta versus none)

| Arm | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| none | 0.9814 | 0.7457 | 0.8974 |
| rot90 | −0.0002 (ns) | +0.0008 (ns) | −0.0003 (ns) |
| peak2_scale_0.25 | **−0.0118** | +0.0071 (94% > 0) | **−0.0127** |
| peak2_scale_2.0 | **−0.0018** | **−0.0228** | **−0.0049** |
| peak_separation_0.75 | **−0.0833** | **−0.0685** | **−0.1135** |
| peak_separation_1.25 | **−0.0332** | **−0.0473** | **−0.0923** |

Bold = 95% bootstrap CI excludes zero.  Full intervals are in
`morphology_paired_deltas.csv`.

## 3. Interpretation

- **The ranking is rotation invariant.** No setting shows a meaningful AUC
  change after a 90-degree rotation (largest shift 0.0008).  The model is not
  using image orientation, which is what a lensing-aware model should do.
- **The model is strongly sensitive to peak separation**, in the expected
  qualitative sense that distorting the two-image geometry destroys
  performance.  The warp also distorts arcs and the deflector, so this is
  sensitivity to multi-image geometry, not proof that the model measures
  Einstein radii.
- **The response to second-image flux is direction-inconsistent.** Suppressing
  the second image *helps* in `D1_TO_D2` but hurts in `MIXED` and `D2_TO_D1`;
  amplifying it hurts everywhere.  A model that had learned a stable
  multi-image flux-ratio rule would respond consistently.  This mirrors the
  per-feature finding that `multi_peak` features transfer best but that many
  other features reverse meaning between pipelines.

Together with the PSF result, the picture is that the model uses genuine
multi-image geometry (rotation invariant, separation sensitive) while its
flux-based reasoning is not stable across simulators.

## 4. Limitations

- The separation warp is global: it rescales arcs and the deflector as well as
  the peak separation, so the AUC drop is a joint effect.
- Second-image scaling changes total flux by design; it is a morphology change,
  not a pure observing-condition change.
- Results use a 4,000-object stratified cap per setting; the paired bootstrap
  is on that subsample.
- Single frozen feature model; the CNN was not re-run for these arms.
