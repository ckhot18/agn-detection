# E8A: E7C source-detection visual audit

## Executive summary

The frozen E7C detector was visually audited on 40 independently sampled
objects (10 from each pipeline × class combination, seed 81), or 200 band
images. It produces useful, clearly distinct segmentation and compact-candidate
measurements, but the panels show that these are thresholded image structures,
not verified astrophysical components. No parameter was changed, no label was
used to alter detection, and E1 v1 plus all earlier experiments remain intact.

The dominant limitation is interpretability. Smooth background/RMS gradients,
blended or extended structure, band-dependent visibility, and occasional edge
candidates all affect the two detection methods differently. This visual audit
therefore supports E7C as an exploratory measurement diagnostic, but not yet as
an E1 v2 production feature extractor.

## Audit design

- **Population:** 10 SLSim lenses, 10 SLSim non-lenses, 10 SIMCT lenses, and
  10 SIMCT non-lenses; all `g,r,i,z,y` images were inspected.
- **Frozen detector:** `Background2D` with the E7C scalar fallback, a 2-pixel
  FWHM Gaussian detection image, 3-RMS threshold, 3 connected pixels, and
  `DAOStarFinder` at the same nominal threshold.
- **Panels:** each object has original FITS, background, residual, RMS,
  smoothed image, segmentation mask, DAO compact candidates, and segmentation
  centroids. Green contours show segmentation; blue `x` marks segmentation
  centroids; red `+` marks DAOStarFinder compact candidates.
- **Inspection flags:** an edge flag is a centroid within 2 pixels of an image
  border; an extended flag is a segmentation area of at least 25 pixels; a
  close-pair flag is two DAO candidates within 4 pixels. These fixed descriptive
  flags are not labels of failure or astrophysical truth.

## Findings from the fixed detector

Across 200 band images, 14 had no segmentation region and 45 had no DAO
candidate. The two methods are not interchangeable: 145 images had both, 41
had segmentation only, 10 had DAO only, and 4 had neither.

| Group | Segmentation candidates / band | DAO candidates / band | Empty segmentation | Empty DAO |
|---|---:|---:|---:|---:|
| SIMCT lens | 1.08 | 1.26 | 3/50 | 15/50 |
| SIMCT non-lens | 1.20 | 1.30 | 0/50 | 12/50 |
| SLSim lens | 1.16 | 1.62 | 0/50 | 13/50 |
| SLSim non-lens | 1.04 | 1.94 | 1/50 | 3/50 |

The class-stratified figures are descriptive only. The 40-object audit is not
powered to establish a class or pipeline effect, and labels were not used in
detection.

### Detector behaviour visible in the panels

- **Blending and extended structure:** 174 segmentation candidates met the
  fixed extended-area flag. Several panels contain one segmentation island that
  covers a visibly multi-peaked or elongated structure, while DAO either marks
  several maxima or none. This is expected without a validated PSF/deblending
  model, and makes raw candidate count a fragile physical proxy.
- **Missed faint peaks:** 41 segmentation-only images and four no-detection
  images show that a compact maximum is not guaranteed even when above-threshold
  connected residual structure exists. Conversely, 10 DAO-only images show that
  compact filtering can respond to a local maximum that does not form a
  three-pixel segmentation island.
- **Edges:** the fixed audit flags 12 segmentation-centroid and 8 DAO-centroid
  edge cases. These require caution: a near-border feature may be a real
  cutout-boundary structure, noise, or a background-model effect. It is not
  valid to call it false without injected truth or annotations.
- **Background subtraction:** panels such as `D1_L00000162` visibly show smooth
  background and RMS gradients across a 41-pixel image. The residual preserves
  the central bright structure, but the resulting threshold is spatially
  dependent. This is a measurement limitation, not evidence that the object is
  misprocessed.
- **Pipeline/class appearance:** the contact sheet shows different apparent
  texture and compact-candidate multiplicity across groups. The summary has
  higher DAO density for the audited SLSim non-lenses (1.94/band) than SIMCT
  lenses (1.26/band), but E4/E7B already establish simulation-domain shift and
  this small visual sample cannot separate artefact, population difference, or
  chance variation.

## What cannot be concluded

There is no injected-source truth, PSF model, photometric calibration, WCS, or
hand-labelled candidate catalogue in this audit. Consequently, neither a
candidate nor a visual flag can be counted as a false detection, missed
astrophysical source, lensed image, or calibrated measurement. The panels are
evidence about the *algorithm's image behaviour*, not a source catalogue.

## Outputs and traceability

- `outputs_v1/sample_manifest.csv`: exact 40-object stratified sample.
- `outputs_v1/panels/`: 40 detailed eight-view inspection panels.
- `outputs_v1/representative_contact_sheet.png`: one representative object per
  pipeline/class group with both detector overlays.
- `outputs_v1/band_audit_diagnostics.csv`: detection counts and fixed visual
  flags at object-band grain.
- `outputs_v1/segmentation_candidates.csv` and `compact_candidates.csv`:
  separate candidate tables; do not merge their identities.
- `outputs_v1/audit_summary.json`: seed, frozen configuration, provenance, and
  aggregate flags.

## Recommended next step

Before any E1 v2 scale-up, run a small injection/recovery or simulated-truth
association study with predeclared matching criteria, stratified by band and
pipeline. It should measure recovery, split/merge behaviour, and edge effects
without using lens-class labels to tune detection. PSF and registration evidence
must precede deblending or cross-band candidate matching.
