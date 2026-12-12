# E7C proof-of-concept report

## Purpose and scope

This is a measurement-engineering proof of concept, not a classifier
experiment. E1 v1, E2, E3, and all prior experiment outputs were not changed.
No classifier was trained, no target labels informed detection settings, and no
claim is made that a detected candidate is an astronomical source or a lens
component.

## Fixed POC protocol

- Input: existing 41 x 41 `grizy` FITS cutouts and `data/interim/manifest.parquet`.
- Sample: seed 42, 25 objects from each of SLSim-lens, SLSim-non-lens,
  SIMCT-lens, and SIMCT-non-lens: 100 objects / 500 band images.
- Detection: per-band sigma-clipped `Background2D` (16-pixel box), 3-RMS,
  three-pixel segmentation after 2-pixel-FWHM Gaussian smoothing; compact
  candidates from `DAOStarFinder` at the same nominal threshold.
- Matching: none. The `r`-to-other-band integer-shift correlation is only a
  diagnostic, not a registration result.

Exact object IDs, input manifest hash, package versions, and the code commit
at execution are in `outputs_poc_v2/sample_manifest.csv` and
`outputs_poc_v2/source_detection_summary.json`.

## Observed diagnostics

All 500 band measurements completed successfully. `Background2D` was used for
499 images; one used the recorded sigma-clipped scalar fallback. The median
number of segmentation candidates was 1 and the median number of compact
candidates was 1. These counts are detector outputs, not source counts.

| Pipeline / class | Mean segmentation candidates | Mean compact candidates |
|---|---:|---:|
| SIMCT lens | 1.104 | 0.688 |
| SIMCT non-lens | 1.288 | 1.648 |
| SLSim lens | 1.376 | 1.896 |
| SLSim non-lens | 1.008 | 1.952 |

The pattern is exploratory only. It is not a comparison of source populations:
the threshold, unknown PSFs, blends, and pipeline-specific image properties can
all change candidate counts.

The residual-pattern shift diagnostic selected zero shift in 71.2% of the 400
`r`-to-other-band comparisons. Median normalized correlations were 0.863 (g),
0.918 (i), 0.765 (z), and 0.615 (y). This supports neither a claim of alignment
nor cross-band coordinate matching; it merely motivates a future registration
and PSF audit before any matching-derived measurement.

## Visual inspection

The [overlay figure](outputs_poc_v2/plots/detection_overlays.png) displays
original images, green segmentation boundaries, and red compact-candidate
markers. It demonstrates that the process can isolate bright structures, but
also shows unresolved blends, threshold-sensitive faint structure, occasional
edge regions, and band-dependent detection loss. These are reasons not to
interpret the candidates as verified astronomical objects.

## Deliverables

- `outputs_poc_v2/sample_manifest.csv`: exact stratified sample.
- `outputs_poc_v2/band_detection_diagnostics.csv`: per-band methods, counts,
  background/RMS statistics, and statuses.
- `outputs_poc_v2/segmentation_candidates.csv` and
  `outputs_poc_v2/compact_candidates.csv`: long-form candidate diagnostics.
- `outputs_poc_v2/alignment_diagnostics.csv`: non-astrometric shift checks.
- `outputs_poc_v2/plots/detection_overlays.png`: original-image overlays.

## Known limitations and decision

FITS headers do not establish pixel units, photometric calibration, PSFs,
pixel scale, or astrometric registration. Background RMS is a detection-scale
estimate, not a calibrated uncertainty. The fixed 2-pixel FWHM and 3-RMS
threshold are engineering choices, not validated observing parameters.

Do not scale this extractor or create E1 v2 features until review confirms that
the overlay behaviour is acceptable and supplies a defensible PSF/alignment
strategy. The next technical experiment should be an injection/recovery or
hand-audited-candidate study stratified by pipeline and band, followed by a
registration check using trustworthy metadata or simulated truth if available.
