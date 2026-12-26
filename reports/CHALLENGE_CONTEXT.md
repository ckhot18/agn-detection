# Official Challenge Context

**Source:** Lensed AGN Static Search Challenge technical note and website text
provided by the user on 2026-12-23. This file summarises the public challenge
information; it is not an official document.

## What the challenge is

- The **Lensed AGN Static Search Challenge** (CBPF organisers: H. Best,
  A. More, P. Bessa, M. Grespan, P. Sharma, with a data-preparation team) asks
  participants to classify lensed AGN from static (coadd) LSST-like cutouts.
- Lensed AGN appear as **multiple point sources around a lens** with optional
  arc features, which is harder than the lensed-galaxy search because the
  lenses are compact and temporal variability is not available.
- The companion challenge is the Lensed Galaxy Static Search Challenge; a
  time-domain effort also exists.

## Data we have

- **Five LSST bands** (`g r i z y`), 1-year simulated coadds, one band per FITS
  file.
- **Two simulation pipelines:** `SLSim` (purely synthetic) and `SIMCT` (real
  HSC field cutouts with injected lensed AGN and contaminants, degraded to
  1-year LSST coadd quality). These are this repository's `D1` and `D2`.
- **Training set:** 50,000 cutouts × 4 simsets × 5 bands = 1,000,000 datafiles
  (small subset: 1,000 cutouts × 4 × 5 = 20,000). The 4 simsets per cutout
  correspond to the two pipelines × lens/non-lens.
- **Labels** in training are encoded in filenames
  `D[x]_[y][id]_[z].fits` (`x`=1 SLSim / 2 SIMCT, `y`=N non-lens / L lens,
  8-digit id, `z`=band), with separate `.fits` label tables.
- **Contaminants** are combinations of red/blue galaxies, red/blue stars, and
  non-lensed AGN simulated with the AGILE catalog.
- Lenses in the training set are evenly split between **doubles and quads**;
  the validation set has a more realistic population split.

## Data we do not have

- The **test set is not public yet**; test filenames will contain only the
  observing band.
- The **scoring metric**, class prevalence, and submission schema are not
  published in the material available to us.

## How this repository maps onto it

- `raw_v3` is the challenge training data (`199,996` simsets matching the
  `D[x]_[y][id]_[z].fits` naming).
- All models here use **pixels only** - never filenames, IDs, or pipeline
  identity - so they remain valid when test filenames lose label information.
- Binary lens/non-lens models: `lens_115` HistGB `0.9807 ± 0.0002` `MIXED` AUC
  (five-seed mean), CNN-4 `0.9879 ± 0.0013` (three-seed mean), seed-42 rank
  fusion `0.9902`; cross-pipeline `0.7420 ± 0.0060` / `0.8965 ± 0.0017`
  (features, five-seed means) and `0.6659 ± 0.0440` / `0.5661 ± 0.0264`
  (CNN, three-seed means).  A 3-seed TTA CNN + feature combined pipeline
  reaches `0.9918` `MIXED` but does not beat the plain feature model under
  shift.
- Masked features handle simsets with missing bands (`80,947` objects).
- **Submission pipeline:** a schema-agnostic writer is built and tested
  (`scripts/write_submission_v3.py`, `src/lensed_agn/submission.py`); official
  schema integration waits for the challenge to publish it.
- **Not yet built:** a doubles-vs-quads classifier and contaminant-subtype
  error analysis.

## Open questions for the challenge

1. What metric is used (AUC, F1, recall at fixed FPR, ...)? This determines
   whether balanced-test precision numbers are relevant.
2. What is the test class prevalence and pipeline mix? Precision and threshold
   choice depend strongly on both.
3. Will the test set contain incomplete-band simsets?
4. Is the doubles/quads distinction scored?
5. What data licence/redistribution terms apply, and may derived results be
   shared? See the drafted organizer request
   [`DATA_TERMS_EMAIL_DRAFT.md`](DATA_TERMS_EMAIL_DRAFT.md) (not yet sent) and
   [`DATA_TERMS_CORRESPONDENCE_LOG.md`](DATA_TERMS_CORRESPONDENCE_LOG.md).
