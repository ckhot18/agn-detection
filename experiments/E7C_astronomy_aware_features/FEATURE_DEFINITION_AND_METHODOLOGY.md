# E7C methodology: astronomy-aware candidate measurements

## Scope and non-goals

E7C is a proof-of-concept measurement pipeline for the existing five-band,
41 x 41 FITS cutouts. It does not modify E1 v1, train a classifier, compute
magnitudes/colours, or claim that a detected maximum is an astrophysical
source. Every output is a *candidate measurement* conditioned on the chosen
background, segmentation, and point-like detection settings.

## Evidence available before implementation

- The FITS audit found one 41 x 41 float64 primary image per band and 4,000
  complete `grizy` objects.
- Headers provide shared `RA_OBJ`/`DEC_OBJ` for a representative object's five
  bands, but no `BUNIT`, photometric zero point, ordinary WCS, pixel scale,
  exposure/noise map, or PSF metadata.
- Equal shape and shared object coordinates do **not** prove sub-pixel band
  registration. E7C records a limited empirical shift diagnostic before any
  cross-band coordinate association is contemplated.
- E4-E6 show severe simulation-domain shift. Measurements are therefore saved
  with pipeline/class metadata for diagnostics, but neither is a feature
  definition and neither is used to alter detection settings.

## Per-band processing

For each finite pixel image independently:

1. Replace non-finite values with a mask. An all-invalid band is recorded as a
   failure; no artificial measurement is emitted.
2. Estimate a local background map and RMS map with Photutils `Background2D`,
   sigma clipping, and a 16-pixel box. On a 41-pixel cutout this is deliberately
   a coarse estimator. If it fails, use a documented sigma-clipped scalar
   median/RMS fallback.
3. Subtract the estimated background. The residual remains in unknown image
   units and is called an **intensity residual**, not flux.
4. Smooth only the detection image with a 2-pixel-FWHM Gaussian kernel. Source
   segmentation uses residual pixels above `3 * background_rms`, requiring at
   least three 8-connected pixels. No deblending is enabled in this POC: at this
   resolution, deblending choices are highly PSF-dependent and uncalibrated.
5. Build a Photutils `SourceCatalog` for each segmentation region. Report label,
   pixel centroid, area, raw residual segment sum, peak residual, second-moment
   semimajor/minor sigma, orientation, and eccentricity where available.
6. Run `DAOStarFinder` with FWHM 2 pixels and a `3 * RMS` threshold. Its results
   are called **compact candidate detections**, not stars, images, or confirmed
   lensed components. The reported kernel-footprint sum is an instrumental/raw
   intensity quantity, not calibrated flux or magnitude.

## Geometric candidate summaries

Per-band derived summaries include segmentation count, compact-candidate count,
nearest compact-candidate distance to cutout centre, brightest/second-brightest
raw candidate intensity ratio when positive and finite, and nearest candidate
pair distance. These are undefined (`NaN`) rather than imputed when their
required candidates do not exist; the candidate counts make that status
explicit.

No lens configuration, image multiplicity, Einstein ring, foreground galaxy,
or central extended component is asserted from these summaries. A segmentation
region near the centre is labelled only `central_segment_candidate` and is
described by its area/shape/relative location.

## Band alignment check and matching policy

For every object and non-reference band, E7C computes a normalized
cross-correlation shift against the `r`-band detection residual over a small
pixel-shift window. The diagnostic measures image-pattern agreement, not an
astrometric solution: colour-dependent morphology and noise can move its peak.

Only if a later audit demonstrates stable near-zero shifts and appropriate PSF
handling may per-band candidate locations be matched. This POC does **not**
produce matched-source colours, cross-band flux ratios, or any other
cross-band source association.

## Uncertainty and failure recording

Each band record stores background method, background RMS, finite-pixel count,
segmentation/DAO counts, and errors. Candidate measurements are accompanied by
the local RMS used for detection. They are measurement diagnostics, not formal
photometric error bars: correlated noise, blending, unknown PSF, unknown pixel
units, and background-model uncertainty are not propagated.

## E1 v2 extraction design after POC review

If the POC is approved, scale using a versioned E1 v2 extractor that emits:

- one object-level row plus one long-form candidate table per band;
- method/version/configuration hashes and failed-detection flags;
- separately named segmentation, compact-candidate, radial-structure, and
  alignment-diagnostic features;
- no calibrated photometry, magnitudes, colours, or cross-band associations
  until calibration/alignment/PSF evidence exists;
- a manifest of candidate detection statuses for quality control before model
  training.

Scaling is explicitly deferred until the stratified 100-object proof-of-concept
overlays, failure rates, shift diagnostics, and candidate distributions are
reviewed.
