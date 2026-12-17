# Phase 2 Report: Dataset Preparation & Exploratory Data Analysis (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/raw_v2/small_dataset` (`4,000` objects, `20,000` FITS images)  
**Scripts:** [`scripts/build_manifest_v2.py`](../../scripts/build_manifest_v2.py), [`scripts/create_splits_v2.py`](../../scripts/create_splits_v2.py), [`scripts/run_eda_v2.py`](../../scripts/run_eda_v2.py)  
**Tests:** [`tests/test_v2_manifest_and_splits.py`](../../tests/test_v2_manifest_and_splits.py) (`17 passed` across full `pytest` suite)

---

## 1. What Was Processed & Validation Results

### 1.1 Object-Level Master Manifest (`Task 1`)
- **Outputs:** `data/interim_v2/manifest_v2.parquet` and `data/interim_v2/manifest_v2.csv`
- **Structure:** Exactly **4,000 rows** (one row per astronomical object), with columns:
  - `object_id`, `pipeline_code` (`D1`/`D2`), `pipeline_name` (`SLSim`/`SIMCT`), `class_code` (`L`/`N`), `label` (`1`/`0`), `ra_obj`, `dec_obj`, `path_g..path_y` (relative paths), and `sha256_g..sha256_y` (SHA-256 digests of every original FITS file).
- **Validations passed:**
  - All `4,000` objects have all 5 bands (`g, r, i, z, y`), `0` missing or duplicate bands.
  - All `20,000` FITS `BAND` headers match their filename band suffix (`0` mismatches).
  - `RA_OBJ` and `DEC_OBJ` are identical across all 5 bands for all `4,000` objects (`0` inconsistencies).
  - All `20,000` referenced file paths exist; original raw files were never modified.

### 1.2 Fixed Object-Level Splits (`Task 2`)
- **Output:** `data/interim_v2/splits_v2.json` (deterministic `seed = 42`)
- **Stratification:** `70% / 15% / 15%` (`700 / 150 / 150` objects) stratified independently within each of `D1_L`, `D1_N`, `D2_L`, `D2_N`. All 5 bands of each object stay together.
- **Evaluation settings & sample counts:**

| Setting | Train (Objects) | Val (Objects) | Test (Objects) | Notes |
|---|---:|---:|---:|---|
| `MIXED` | `2,800` (`700` per group) | `600` (`150` per group) | `600` (`150` per group) | Mixed SLSim + SIMCT |
| `D1_TO_D2` | `1,400` (`700 D1_L`, `700 D1_N`) | `300` (`150 D1_L`, `150 D1_N`) | `300` (`150 D2_L`, `150 D2_N`) | Held-out SIMCT test |
| `D2_TO_D1` | `1,400` (`700 D2_L`, `700 D2_N`) | `300` (`150 D2_L`, `150 D2_N`) | `300` (`150 D1_L`, `150 D1_N`) | Held-out SLSim test |

- **Validations passed:** Zero object overlap between train/val/test in all strata and all 3 settings; exact group counts verified by automated checks and `pytest`.

---

## 2. Quantitative Pixel-Value Distributions (`Task 3`)

Full per-group, per-band statistics (median and IQR across `1,000` objects per group) are saved in [`reports/eda_v2/eda_group_band_summary.csv`](eda_group_band_summary.csv). Key medians across the `1,000` objects in each group:

| Group | Band | `p01` (median) | `p50` (median) | `p99` (median) | `max` (median) | `std` (median) |
|---|---|---:|---:|---:|---:|---:|
| `D1_L` (SLSim Lens) | `g` | -0.123 | 0.0228 | 1.568 | 2.833 | 0.290 |
| `D1_N` (SLSim Non-Lens) | `g` | -0.130 | 0.0153 | 1.566 | 3.184 | 0.284 |
| `D2_L` (SIMCT Lens) | `g` | -0.135 | 0.0104 | 0.581 | 0.978 | 0.125 |
| `D2_N` (SIMCT Non-Lens) | `g` | -0.137 | 0.0108 | 0.589 | 0.883 | 0.130 |
| `D1_L` (SLSim Lens) | `i` | -0.261 | 0.0712 | 5.581 | 9.972 | 1.008 |
| `D1_N` (SLSim Non-Lens) | `i` | -0.282 | 0.0280 | 3.031 | 6.321 | 0.573 |
| `D2_L` (SIMCT Lens) | `i` | -0.294 | 0.0322 | 2.179 | 3.474 | 0.446 |
| `D2_N` (SIMCT Non-Lens) | `i` | -0.301 | 0.0323 | 2.194 | 3.365 | 0.447 |
| `D1_L` (SLSim Lens) | `y` | -1.226 | 0.2228 | 7.408 | 10.254 | 1.489 |
| `D1_N` (SLSim Non-Lens) | `y` | -1.302 | 0.0915 | 3.432 | 5.647 | 0.844 |
| `D2_L` (SIMCT Lens) | `y` | -1.369 | 0.0842 | 2.920 | 4.361 | 0.818 |
| `D2_N` (SIMCT Non-Lens) | `y` | -1.371 | 0.0815 | 2.866 | 4.293 | 0.821 |

*(Note: Pixel values are in uncalibrated raw units; do not interpret them as physical fluxes or magnitudes.)*

---

## 3. Visualisations & Explanations

1. **Median & Standard Deviation Across Bands:** [`fig1_band_distributions_median_std.png`](figures/fig1_band_distributions_median_std.png) — Shows `p50` and `std` across `g, r, i, z, y` on a symlog scale. Both `p50` and `std` increase from `g` to `y` in all four groups, and `D1_L` stands out with higher `p50` and `std` than `D1_N`, `D2_L`, and `D2_N` in `r, i, z, y`.
2. **Upper Tail (`p99` & `max`) Across Bands:** [`fig2_band_distributions_p99_max.png`](figures/fig2_band_distributions_p99_max.png) — Shows that `D1` has systematically higher `p99` and `max` than `D2` across **all five bands** (`g` through `y`).
3. **Pooled Pixel Histograms:** [`fig3_pixel_histograms_by_band.png`](figures/fig3_pixel_histograms_by_band.png) — Compares pixel density on a log y-axis (`n = 200` objects/group, `seed = 42`). Negative tails (`< 0`) are closely aligned between `D1` and `D2`, whereas the positive tail (`> 1`) is substantially heavier in `D1` (especially `D1_L`) than in `D2`.
4. **Shared Linear Montage:** [`fig4_montage_shared_linear.png`](figures/fig4_montage_shared_linear.png) — 8 representative objects (`seed = 42`, 2 per group: `D1_L00000089`, `D1_L00000773`, `D1_N00000433`, `D1_N00000438`, `D2_L02000085`, `D2_L02000697`, `D2_N02000094`, `D2_N02000526`) displayed with common linear `[vmin, vmax]` per band across all 4 groups. Preserves the true raw-unit brightness contrast: `D1` objects appear noticeably brighter and higher-contrast than `D2`.
5. **Shared `asinh` Montage:** [`fig5_montage_shared_asinh.png`](figures/fig5_montage_shared_asinh.png) — Same 8 objects displayed with a common `asinh(x / scale)` display transformation per band (avoiding ordinary `log` due to negative pixel values). This reveals faint extended structure in `D2` while keeping `D1` and `D2` on an identical display scale. Notably, `D2_L02000085` in `g`-band shows a visibly elevated uniform background level compared to the other stamps.

---

## 4. Observations vs. Unproven Hypotheses

### Directly Observed Facts
1. **Intensity gap is consistent across all 5 bands:** `D1` (`SLSim`) has ~2x–3x higher median `p99` and `max` than `D2` (`SIMCT`) in every band (`g, r, i, z, y`), and ~10x higher extreme `global_max` (`329–718` vs `20–69`).
2. **Negative-tail noise floor is similar:** `p01` medians are very close between `D1` and `D2` across all bands (`-0.123` to `-0.137` in `g`; `-1.23` to `-1.37` in `y`).
3. **Class separation differs strongly between pipelines in simple pixel summaries:**
   - Within `D1`, `D1_L` has ~1.8x–2.5x higher `p50`, `p99`, and `std` than `D1_N` in `r, i, z, y`.
   - Within `D2`, `D2_L` and `D2_N` have nearly identical `p50`, `p99`, `max`, and `std` medians across all 5 bands.
4. **Visual appearance:** In the shared-scale montages, `D1` examples show sharper/higher-contrast point-like cores, whereas `D2` examples appear fainter and more diffuse, with occasional elevated stamp backgrounds (`D2_L02000085` `g`-band).

### Hypotheses Remaining Unproven (Do Not Assume Causation)
- Whether the `D1` vs `D2` intensity/PSF/background differences are caused by differing zero-points, exposure/coadd scaling, seeing/PSF models, or galaxy/AGN population priors.
- Whether brightness or background differences *cause* cross-pipeline domain shift (must be tested via Phase 4–8 baselines, ablations, and controlled interventions).

---

## 5. Next Steps Before Baseline Training

1. Keep `data/interim_v2/manifest_v2.parquet` and `data/interim_v2/splits_v2.json` frozen.
2. In Phase 4, extract the 56 E1 features (or a clean v2 feature module) strictly from pixel arrays, never using metadata (`object_id`, `RA_OBJ`, `DEC_OBJ`, `XCEN`, `YCEN`, `EXTEND`, `pipeline_*`).
3. Fit all scalers/imputers strictly on the training split of each setting (`MIXED`, `D1_TO_D2`, `D2_TO_D1`), and evaluate `D1_TO_D2` / `D2_TO_D1` on the held-out `300`-object target test sets only once per frozen model.
