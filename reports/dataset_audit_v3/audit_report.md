# Dataset Audit Report: `raw_v3` (`data/raw/all_data`)

**Audit Date:** 2026-12-19  
**Script:** [`scripts/inspect_raw_v3.py`](../../scripts/inspect_raw_v3.py)  
**Outputs:**
- [`reports/dataset_audit_v3/inventory.json`](inventory.json)
- [`reports/dataset_audit_v3/fits_integrity.json`](fits_integrity.json)
- [`reports/dataset_audit_v3/cross_version_comparison.json`](cross_version_comparison.json)

---

## 1. Stage 1 — Inventory (Complete Dataset)

- **Runtime:** `6.79s` (via `os.scandir` + 5-bit band bitmask per object)
- **Subdirectories:** `0` (flat directory)
- **Total files:** `901,298` (100% `.fits`, `0` non-FITS files)
- **Total size:** `15,574,429,440` bytes (`14.505 GiB`)
- **File size distribution:** Every file is `17,280` bytes (`min = 17,280`, `max = 17,280`)
- **Filename patterns:**
  - `D<DIGITS>_L<DIGITS>_<BAND>.fits`: `450,861` files
  - `D<DIGITS>_N<DIGITS>_<BAND>.fits`: `450,437` files
  - Unmatched filenames: `0`
- **Object & 5-band completeness:**
  - **Total objects:** `199,996` (`D1_L`: `50,000`, `D1_N`: `50,000`, `D2_L`: `49,998`, `D2_N`: `49,998`)
  - **Complete 5-band objects (`g, r, i, z, y`):** `119,049` (`59.53%`)
    - `D1_L`: `29,950` | `D1_N`: `29,759` | `D2_L`: `29,648` | `D2_N`: `29,692`
  - **Incomplete objects (missing ≥1 band):** `80,947` (`40.47%`)
    - `D1_L`: `20,050` | `D1_N`: `20,241` | `D2_L`: `20,350` | `D2_N`: `20,306`
  - **Duplicate band files:** `0`

## 2. Stage 2 — FITS Integrity (Complete Dataset: 901,298 Files)

- **Scope:** All `901,298` FITS files inspected (`sample_limit: null`; runtime `4729.6s`).
- **Structure:** `901,298 / 901,298` have `1` Primary HDU, shape `(41, 41)`, dtype `>f8`.
- **Headers:** `2` distinct header-key groups observed:
  - Group 1 (`450,877` files): `SIMPLE, BITPIX, NAXIS, NAXIS1, NAXIS2, RA_OBJ, DEC_OBJ, XCEN, YCEN, COADDYR, BAND` (`EXTEND` absent in `450,877` files).
  - Group 2 (`450,421` files): `SIMPLE, BITPIX, NAXIS, NAXIS1, NAXIS2, EXTEND, RA_OBJ, DEC_OBJ, COADDYR, BAND` (`XCEN` and `YCEN` absent in `450,421` files).
- **Quality:** `0` `BAND` mismatches, `0` NaN, `0` Inf, `0` constant, `0` all-zero, `0` empty, `0` corrupted files, `0` duplicate band files.
- **Scope note:** These checks verify FITS structural and pixel-array integrity only; they do not establish external photometric calibration or astrophysical validity.

## 3. Stage 3 — Cross-Version Comparison (`raw_v3` vs `raw_v2`)

- **Runtime:** `101.30s`
- **Object ID overlap:** `4,000 / 4,000` (`100%` of `raw_v2` object IDs are present in `raw_v3`).
- **Exact file overlap (filename + SHA-256):** `18,052 / 20,000` `raw_v2` files match identically in `raw_v3` (`0` hash mismatches; `1,948` `raw_v2` files are absent in `raw_v3`).
- **Implication:** `raw_v2` is a subset of `raw_v3`, not an independent sample. Any `raw_v3` evaluation must keep `raw_v2` overlap in mind if comparing across versions.

## 4. Scalable `raw_v3` Pipeline Plan

1. **Manifest (`build_manifest_v3.py`):** Stream `data/raw/all_data` with `os.scandir`, record `n_bands`, `band_mask`, and `is_complete_5band` per object. Do not drop incomplete objects silently—flag them explicitly so downstream pipelines can filter `is_complete_5band == True` (`119,049` objects) or handle missing bands intentionally.
2. **Storage:** Store complete 5-band objects in chunked/memmapped format (e.g. `float32` `(119049, 5, 41, 41)` ≈ `3.73 GiB`, or HDF5/Zarr/NPZ chunks) rather than loading all `901,298` FITS files at training time.
3. **Splits (`create_splits_v3.py`):** Stratify at `object_id` level on `complete_5band` objects (`119,049`), preserving `MIXED`, `D1_TO_D2`, and `D2_TO_D1` protocols.
