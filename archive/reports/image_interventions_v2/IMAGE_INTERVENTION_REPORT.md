# Phase 8: Controlled Image-Level Interventions Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/raw_v2/small_dataset` (`4,000` objects, `20,000` FITS images)  
**Script:** [`scripts/run_image_interventions_v2.py`](../../scripts/run_image_interventions_v2.py)  
**Tests:** [`tests/test_v2_image_interventions.py`](../../tests/test_v2_image_interventions.py) (`26 passed` across full `pytest` suite)

---

## 1. Transformation Definitions & Justifications

- **Arm A (`original`, Control):** Unmodified `raw_v2` FITS images and `e1_features_v2.parquet`.
- **Arm B (`background_subtraction_only`):** Per-image, per-band `3-sigma` clipped median subtraction (`sigma_clipped_stats(..., sigma=3.0, maxiters=5)`). Excludes bright source/arc pixels from the background estimate and preserves negative pixel values without clipping.
- **Arm C (`background_subtraction_plus_noise_normalization`):** Arm B followed by division by the `3-sigma` clipped `std` (`max(std, 1e-6)`), normalizing background noise scale while preserving negative values and relative source-to-noise contrast.
- **Arm D (`intensity_normalization`, Skipped):** Pixel units are uncalibrated (`BUNIT` absent), and Phase 7 showed `brightness_intensity` carries genuine lensing/AGN signal (`0.8846` MIXED AUC; `0.6439`/`0.6434` transfer). Arbitrary per-image min-max or unit-norm scaling would destroy inter-band flux ratios.

---

## 2. Domain-Separability Results (`HistGradientBoosting` Pipeline Classifier)

Full JSON: [`domain_separability.json`](../../experiments/image_interventions_v2/domain_metrics/domain_separability.json)

| Intervention Arm | Overall ROC-AUC | Lens-only ROC-AUC | Non-Lens-only ROC-AUC |
|---|---:|---:|---:|
| `original` (Control) | **0.9935** | **0.9936** | **0.9946** |
| `background_subtraction_only` | 0.9750 (`-0.0185`) | 0.9651 (`-0.0285`) | 0.9820 (`-0.0126`) |
| `background_subtraction_plus_noise_normalization` | 0.9751 (`-0.0184`) | 0.9685 (`-0.0251`) | 0.9798 (`-0.0148`) |

**Observation:** Both interventions slightly reduce `D1` vs `D2` separability (`0.9935 -> 0.9750`), but `D1` and `D2` remain >97% separable.

---

## 3. Lens-Detection Results (Validation-Selected Best Model)

Full CSV: [`lens_comparison.csv`](../../experiments/image_interventions_v2/lens_detection_metrics/lens_comparison.csv)

| Intervention Arm | `MIXED` AUC (`Δ`) | `D1_TO_D2` AUC (`Δ`) | `D2_TO_D1` AUC (`Δ`) |
|---|---:|---:|---:|
| `original` (Control) | **0.9226** (`0.0000`) | **0.7017** (`0.0000`) | 0.6175 (`0.0000`) |
| `background_subtraction_only` | 0.9195 (`-0.0031`) | 0.6934 (`-0.0083`) | 0.6424 (`+0.0249`) |
| `background_subtraction_plus_noise_normalization` | 0.9125 (`-0.0101`) | 0.6342 (`-0.0675`) | **0.6742** (`+0.0567`) |

**Key Finding — Asymmetric Transfer:**
- `background_subtraction_only` nearly preserves `MIXED` (`0.9195` vs `0.9226`) and `D1_TO_D2` (`0.6934` vs `0.7017`) while improving `D2_TO_D1` (`+0.0249`).
- `background_subtraction_plus_noise_normalization` improves `D2_TO_D1` further (`0.6175 -> 0.6742`, `+0.0567`) **but** degrades `D1_TO_D2` (`0.7017 -> 0.6342`, `-0.0675`).
- Neither intervention achieves symmetric cross-pipeline improvement.

---

## 4. Visual Audit

Visual audit montage: [`fig1_visual_audit_iband.png`](../../experiments/image_interventions_v2/visual_audit/fig1_visual_audit_iband.png) (`i`-band for `D1_L00000000`, `D1_N00000000`, `D2_L02000000`, `D2_N02000000`). Central sources, extended arcs, and background noise structure remain intact across all three arms without introducing artificial artifacts.

---

## 5. Recommended Next Experiment (Phase 9)

Since single-image background/noise normalization alone produces asymmetric transfer (`+0.0567` `D2_TO_D1`, `-0.0675` `D1_TO_D2`) and leaves `D1`/`D2` >97% separable, Phase 9 should evaluate **feature-level domain alignment** (e.g., CORAL / training-split feature standardization) and **data augmentation** on the fixed `splits_v2.json` partitions.
