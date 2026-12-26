# Initial Dataset Audit: `data/raw_v2/small_dataset`

> **Archive note (2026-12-26):** paths below describe the historical v2 run.
> The v2 script now lives at
> [`archive/scripts/inspect_raw_v2.py`](../../archive/scripts/inspect_raw_v2.py)
> and the local v2 data at `archive/data/raw_v2/` (gitignored).

**Audit Date:** 2026-12-17  
**Dataset Path:** `archive/data/raw_v2/small_dataset` (historical: `data/raw_v2/small_dataset`)  
**Inspection Script:** [`archive/scripts/inspect_raw_v2.py`](../../archive/scripts/inspect_raw_v2.py)  
**Machine-Readable Summary:** [`reports/dataset_audit/raw_v2_inspection_summary.json`](raw_v2_inspection_summary.json)

---

## 1. Executive Summary

We systematically audited the revised small dataset in `data/raw_v2/small_dataset` without modifying any raw files, extracting features, or training models.

- **Scale and completeness:** The dataset contains **20,000 FITS files** (`345,600,000` bytes / `329.59 MiB` total, each file exactly `17,280` bytes), representing **4,000 unique astronomical objects**, each with a complete set of **5 optical bands** (`g`, `r`, `i`, `z`, `y`).
- **Structure and integrity:** Every single FITS file (20,000 / 20,000) opened cleanly with 1 Primary HDU containing a `(41, 41)` big-endian float64 (`>f8`) 2D array. There are **0 corrupted files**, **0 NaNs**, **0 Inf values**, **0 constant/all-zero images**, **0 duplicate 2D images**, and **0 duplicate 5-band objects**.
- **Class and pipeline balance:** By filename convention (`<prefix>_<class><id>_<band>.fits`), the dataset is perfectly balanced across two prefixes (`D1`: 2,000 objects; `D2`: 2,000 objects) and two class codes (`L`: 2,000 objects; `N`: 2,000 objects), yielding **1,000 objects** in each of `D1_L`, `D1_N`, `D2_L`, and `D2_N`.
- **Key findings vs. v1:** Unlike the earlier v1 dataset (where FITS headers only had `RA_OBJ` and `DEC_OBJ`), `raw_v2` includes `BAND` and `COADDYR = 1` in all 20,000 files, plus **`XCEN` and `YCEN` exclusively in `D1` files (10,000/10,000)** and **`EXTEND = T` exclusively in `D2` files (10,000/10,000)**. Additionally, `D2` object IDs use `02000000–02000999` (whereas v1 used `00000000–00000999`).
- **Observed domain difference & missing metadata:** Neither `SLSim`/`SIMCT` nor `lensed`/`non-lensed` strings appear explicitly in `data/raw_v2`; those mappings are inherited from v1 documentation (`D1` -> `SLSim`, `D2` -> `SIMCT`, `L` -> `1`, `N` -> `0`) and should be confirmed. FITS headers lack pixel scale, PSF/FWHM, seeing, sky background, and photometric zero-point/calibration units. Directly observed pixel ranges also differ sharply between `D1` (`global_max` ~329–718) and `D2` (`global_max` ~20–69).

---

## 2. Complete Dataset Inventory

Under `data/raw_v2/`:
- `data/raw_v2/small_dataset.zip`: `267,990,469` bytes (`255.58 MiB`), containing `20,001` zip entries (`1` directory `small_dataset/` + `20,000` `.fits` files; `0` non-FITS entries).
- `data/raw_v2/small_dataset/`: Already extracted. Contains a single nested subdirectory `data/raw_v2/small_dataset/small_dataset/`.

Inside `data/raw_v2/small_dataset/small_dataset/`:
- **Total files:** `20,000`
- **File formats:** `100%` `.fits` (`20,000` files)
- **Non-FITS files (CSV, JSON, Parquet, README, label files):** `0`
- **File sizes:** Every file is exactly `17,280` bytes (`min = 17,280`, `max = 17,280`).
- **Total extracted size:** `345,600,000` bytes (`329.59 MiB`).
- **Missing, duplicate, or unexpected files:** `0` unmatched filenames; `0` missing or extra files.

---

## 3. FITS Structure and Image Dimensions

All `20,000` FITS files were opened and read with `astropy.io.fits` (`memmap=False`):
- **HDU count per file:** `1` Primary HDU (`20,000 / 20,000` files). No image extensions or binary tables.
- **Image dimensions (`NAXIS`, `NAXIS1`, `NAXIS2`):** `2D` array of shape `(41, 41)` (`1,681` pixels per image) in `20,000 / 20,000` files (`100%`).
- **Data type:** `BITPIX = -64`, corresponding to big-endian 64-bit floating-point (`>f8` / `float64`) in `20,000 / 20,000` files (`100%`).
- **Unreadable or corrupted files:** `0`.

---

## 4. Five-Band Grouping Findings

Every filename strictly matches the regular expression `^(D\d+)_([A-Za-z0-9]+)_([grizy])\.fits$`:
- **Example filenames:**
  - `data/raw_v2/small_dataset/small_dataset/D1_L00000000_g.fits`
  - `data/raw_v2/small_dataset/small_dataset/D2_L02000279_y.fits`
  - `data/raw_v2/small_dataset/small_dataset/D2_N02000990_z.fits`
- **Band counts:** Exactly `4,000` files for each of `g`, `r`, `i`, `z`, and `y`.
- **Object-level completeness:** Grouping by `object_id = <prefix>_<obj_code>` yields **4,000 unique objects**, and **4,000 / 4,000 (100%)** have exactly one file in each of the 5 bands (`g`, `r`, `i`, `z`, `y`).
- **Header-to-filename consistency:**
  - The FITS header `BAND` keyword matches the filename band suffix in **20,000 / 20,000 (100%)** files (`0` mismatches).
  - `RA_OBJ` and `DEC_OBJ` are identical across all 5 bands for **4,000 / 4,000 (100%)** objects (`0` inconsistencies).
- **Important grouping rule:** Always include the `<prefix>` (`D1_` or `D2_`) in `object_id` (i.e., `D1_L00000000`), not just the numeric suffix, to guarantee uniqueness across pipelines. (In `raw_v2`, `D1` and `D2` numeric IDs also do not collide: `0` collisions.)

---

## 5. Label Distribution and Mapping

- **Where labels are stored:** There is **no separate label CSV/JSON file** in `data/raw_v2`. Labels are encoded solely in the filename object-code prefix (`L` vs `N`).
- **Observed counts:**
  - `L`: `2,000` objects (`10,000` FITS files, `50.0%`)
  - `N`: `2,000` objects (`10,000` FITS files, `50.0%`)
- **Label mapping:**
  - **Confirmed from v1 repository (`data/interim/manifest.csv` and `README.md`):** `L` -> `target = 1` (lensed AGN), `N` -> `target = 0` (non-lensed AGN / contaminant).
  - **Status in `raw_v2`:** No documentation file inside `data/raw_v2` explicitly defines `L` and `N`, so this mapping is inherited from the v1 challenge schema and should be verified against the v2 release notes if any exist.
- **Class imbalance:** None. The dataset is exactly `50.0% / 50.0%` balanced overall and within each prefix (`D1` and `D2`).

---

## 6. SLSim / SIMCT Distribution

- **Where pipeline identity is stored:** Neither `SLSim` nor `SIMCT` appears in any filename or FITS header in `data/raw_v2`. Instead, files carry prefixes `D1` and `D2` and distinct FITS header schemas.
- **Observed object counts:**
  - `D1_L`: `1,000` objects (`L00000000` to `L00000999`) — `25.0%`
  - `D1_N`: `1,000` objects (`N00000000` to `N00000999`) — `25.0%`
  - `D2_L`: `1,000` objects (`L02000000` to `L02000999`) — `25.0%`
  - `D2_N`: `1,000` objects (`N02000000` to `N02000999`) — `25.0%`
  - **Total:** `2,000` `D1` objects (`50.0%`), `2,000` `D2` objects (`50.0%`).
- **Pipeline mapping:**
  - **Inferred from v1 project manifest (`data/interim/manifest.csv`):** `D1` = `SLSim`, `D2` = `SIMCT`.
  - **Directly observed distinction in `raw_v2`:** `D1` and `D2` have 100% disjoint FITS header schemas (`XCEN`/`YCEN` in `D1` vs `EXTEND` in `D2`), disjoint object-ID numbering (`00000xxx` vs `02000xxx`), and ~10x–20x different peak pixel ranges.

---

## 7. FITS Metadata Findings

Exactly **2 distinct FITS header schemas** exist across all 20,000 files:

| Header Keyword | `D1` (`10,000` files) | `D2` (`10,000` files) | Meaning / Observed Values |
|---|---|---|---|
| `SIMPLE` | Present (`True`) | Present (`True`) | Standard FITS boolean |
| `BITPIX` | Present (`-64`) | Present (`-64`) | 64-bit float (`>f8`) |
| `NAXIS`, `NAXIS1`, `NAXIS2` | Present (`2`, `41`, `41`) | Present (`2`, `41`, `41`) | 2D `41 x 41` image |
| `EXTEND` | **Absent** | **Present (`True`)** | FITS extension flag (all `D2` files) |
| `RA_OBJ`, `DEC_OBJ` | Present (float) | Present (float) | Object sky coordinates (e.g. `D1`: `RA ~62.7, DEC ~-35.4`; `D2`: `RA ~148.3–226.7, DEC ~1.7–42.5`) |
| `XCEN`, `YCEN` | **Present (int)** | **Absent** | Pixel center on parent chip/coadd (e.g. `XCEN=13963, YCEN=5588`) |
| `COADDYR` | Present (`1`) | Present (`1`) | Always `1` across all 20,000 files |
| `BAND` | Present (`g/r/i/z/y`) | Present (`g/r/i/z/y`) | Matches filename band 100% |

**Missing physical/observational metadata (not present in any FITS header):**
- Pixel scale (`CDELT1/2`, `CD1_1..2_2`, `PIXSCALE`, WCS)
- PSF / seeing (`FWHM`, `SEEING`, `PSF_*`)
- Sky background / noise (`SKY`, `BG`, `SKYSIG`, `RDNOISE`)
- Photometric calibration (`MAGZERO`, `ZEROPOINT`, `BUNIT`, `EXPTIME`, `GAIN`)
- Telescope / instrument / simulator provenance (`TELESCOP`, `INSTRUME`, `ORIGIN`, `PIPELINE`)

---

## 8. Data Quality Issues

- **Missing / invalid / corrupted values:** `0` corrupted files, `0` NaNs, `0` Infs, `0` constant images, `0` all-zero images.
- **Shape / dtype inconsistencies:** `0` (all `20,000` are `(41, 41)` `>f8`).
- **Exact duplicates:** `0` duplicate 2D images (by MD5 of raw bytes) and `0` duplicate 5-band objects.
- **Shared sky coordinates:** `0` duplicate `(RA_OBJ, DEC_OBJ)` pairs across the `4,000` objects.
- **Notable numerical distribution gap (`D1` vs `D2`):**
  - `D1` images have substantially higher peak pixel values (`global_max`: `329.31` to `718.48` across bands/classes) and higher median pixel values (`0.015` to `0.223`) than `D2` (`global_max`: `20.03` to `69.35`; median: `0.010` to `0.084`).
  - Within `D1`, `D1_L` has noticeably higher median `std` and `p99` than `D1_N` in `r/i/z/y` (e.g. `i`-band `median_p99`: `5.58` for `D1_L` vs `3.03` for `D1_N`), whereas `D2_L` and `D2_N` have very similar `median_p99` (`2.18` vs `2.19` in `i`-band).
  - *Caution:* Pixel units are uncalibrated (`BUNIT` absent); do not interpret pixel values as calibrated physical fluxes.

---

## 9. Potential Leakage Risks

1. **Band-level splitting:** Splitting at the FITS-file level instead of the `object_id` level would leak the same astronomical object across train and test sets. All 5 bands of an `object_id` must stay together.
2. **Metadata / header leakage:**
   - `XCEN`/`YCEN` vs `EXTEND` deterministically identifies `D1` vs `D2` with 100% accuracy.
   - `RA_OBJ`/`DEC_OBJ` are in different sky regions for `D1` vs `D2`.
   - Filenames (`D1_`, `D2_`, `_L`, `_N`) and `object_id` encode pipeline and label.
   - **Rule:** Never pass filenames, `object_id`, `RA_OBJ`, `DEC_OBJ`, `XCEN`, `YCEN`, `EXTEND`, or `pipeline` as features to the lens classifier.
3. **Preprocessing leakage:** Any scaling, normalization, or feature selection must be fit strictly on the training split.
4. **Near-duplicate / shared-parent risk:** Exact duplicates and identical `(RA_OBJ, DEC_OBJ)` pairs are `0`, though near-duplicates (e.g., rotated or slightly shifted cutouts) have not yet been checked.

---

## 10. Unknowns and Assumptions

1. **Unverified inside `raw_v2` itself:** That `D1` = `SLSim`, `D2` = `SIMCT`, `L` = lensed AGN (`1`), and `N` = non-lensed AGN (`0`). This is inferred from v1 (`data/interim/manifest.csv`) and needs confirmation from challenge documentation/organisers for `raw_v2`.
2. **Reason for `raw_v2` differences vs v1:** Why `raw_v2` added `XCEN`/`YCEN`/`EXTEND`/`COADDYR`/`BAND` and changed `D2` IDs to `02000xxx` (and why `D1` peak values are ~10x higher than `D2` while pixel units are undocumented) is unknown without release notes.
3. **Missing physical calibration:** Pixel scale (arcsec/pixel), units (counts vs nanomaggies vs e-/s), PSF FWHM, and background subtraction method are unknown.

---

## 11. Recommended Processed Dataset Structure

Do not modify `data/raw_v2/`. Create a versioned `v2` layout separate from v1:

- **Object-level manifest:** `data/interim_v2/manifest_v2.parquet` (and `.csv`), **1 row per object (`4,000` rows)** (or 1 row per file = `20,000` rows with `object_id` grouping, matching v1's `src/lensed_agn/manifest.py`, plus an object-level summary table). Columns:
  - `object_id` (e.g. `D1_L00000000`), `pipeline_code` (`D1`/`D2`), `pipeline` (`SLSim`/`SIMCT`, once confirmed), `label` (`L`/`N`), `target` (`1`/`0`), `sim_id` (`00000000`), `ra_obj`, `dec_obj`, `coaddyr`, `dataset_version` (`raw_v2`), and `path_g`, `path_r`, `path_i`, `path_z`, `path_y` (relative paths).
- **Consistent 5-band tensor (for CNN / fast loading):** `data/processed_v2/images_v2.npz` or `.npy` shaped `(4000, 5, 41, 41)` in `float32` (total ~`134.5 MB` uncompressed, easily fits in RAM), ordered `("g", "r", "i", "z", "y")` and aligned row-for-row with `manifest_v2`.
- **Fixed leakage-safe splits:** `data/interim_v2/splits_v2.json` defining object-level stratified train/val/test IDs for:
  1. Mixed-pipeline (`D1 + D2`),
  2. Cross-pipeline `D1 -> D2`,
  3. Cross-pipeline `D2 -> D1`.

---

## 12. Exact Next Steps Before Baseline Training

1. **Confirm v2 conventions:** Verify with challenge release notes / organisers that `D1` = `SLSim`, `D2` = `SIMCT`, `L` = `1`, `N` = `0`, and ask about pixel units, pixel scale, and why `D1` vs `D2` differ by ~10x in peak pixel values.
2. **Build `manifest_v2` and `splits_v2`:** Implement a small, tested script to generate `data/interim_v2/manifest_v2.parquet` and fixed object-level splits (`mixed`, `D1->D2`, `D2->D1`), plus SHA-256 checksums for `raw_v2`.
3. **Run Phase 2 EDA (pixels & cutouts):** Generate per-pipeline, per-class, per-band pixel distribution plots and visual cutout montages to inspect the `D1` vs `D2` scale difference before extracting the 56 E1 features or training any baseline.

---

## NEXT STAGE HANDOFF

```text
CONTEXT: AGN Lensing Static Search Challenge — Revised Dataset (data/raw_v2/small_dataset) Audit Complete

WHAT THE DATASET CONTAINS:
- Location: data/raw_v2/small_dataset/small_dataset/ (extracted from data/raw_v2/small_dataset.zip, 267,990,469 bytes).
- Contents: Exactly 20,000 FITS files (345,600,000 bytes total; every file is 17,280 bytes). Zero non-FITS files, zero label/metadata CSVs.
- Objects: 4,000 unique astronomical objects, 100% complete across 5 bands (g, r, i, z, y).

FILE ORGANIZATION & FIVE-BAND GROUPING:
- Filename pattern: <prefix>_<class><8-digit-id>_<band>.fits (e.g. D1_L00000000_g.fits, D2_N02000990_z.fits).
- Always group by object_id = <prefix>_<class><8-digit-id> (4,000 objects, 5 bands each).
- BAND header matches filename band in 20,000/20,000 files; RA_OBJ/DEC_OBJ match across all 5 bands in 4,000/4,000 objects.

CONFIRMED COUNTS, LABELS & PIPELINE DISTRIBUTION:
- D1_L: 1,000 objects (L00000000–L00000999)
- D1_N: 1,000 objects (N00000000–N00000999)
- D2_L: 1,000 objects (L02000000–L02000999)
- D2_N: 1,000 objects (N02000000–N02000999)
- Note: L=1 (lensed), N=0 (non-lensed), D1=SLSim, D2=SIMCT are inherited from v1 (data/interim/manifest.csv); raw_v2 itself contains no explicit SLSim/SIMCT or lensed/non-lensed strings.

FITS STRUCTURE & METADATA:
- All 20,000 files have 1 Primary HDU, shape (41, 41), dtype >f8 (float64).
- All files have: SIMPLE, BITPIX=-64, NAXIS=2, NAXIS1=41, NAXIS2=41, RA_OBJ, DEC_OBJ, COADDYR=1, BAND.
- D1-only (10,000/10,000): XCEN, YCEN (no EXTEND).
- D2-only (10,000/10,000): EXTEND=T (no XCEN/YCEN).
- Missing from headers: pixel scale, PSF/FWHM, seeing, sky background, photometric zero-point/BUNIT.

DATA QUALITY & DOMAIN DIFFERENCES:
- 0 corrupted files, 0 NaNs, 0 Infs, 0 constant/all-zero images, 0 duplicate 2D images, 0 duplicate 5-band objects, 0 duplicate (RA_OBJ, DEC_OBJ).
- Major D1 vs D2 pixel-range difference: D1 global_max is 329–718 across bands, whereas D2 global_max is 20–69 (~10x-20x lower).

WHAT NEEDS TO BE PROCESSED NEXT:
1. Build data/interim_v2/manifest_v2.parquet (4,000 object rows or 20,000 file rows with object_id grouping) + SHA-256 provenance.
2. Create fixed object-level stratified splits in data/interim_v2/splits_v2.json for Mixed, D1->D2, and D2->D1.
3. Run Phase 2 EDA (pixel distributions + cutout montages) before extracting features or training baselines.

WARNINGS & UNRESOLVED QUESTIONS:
- Never use raw_v2 filenames, object_id, RA_OBJ, DEC_OBJ, XCEN, YCEN, EXTEND, or pipeline as model features (100% pipeline/label leakage).
- Keep all 5 bands of an object_id in the same split; never edit data/raw_v2/.
- Unresolved: confirm D1=SLSim, D2=SIMCT, L=1, N=0 for v2, and clarify pixel units/scale and the ~10x D1 vs D2 intensity difference.
```
