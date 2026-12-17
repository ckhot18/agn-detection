# Baseline Modeling Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/raw_v2/small_dataset` (`4,000` objects, `20,000` FITS images)  
**Feature Extraction Script:** [`scripts/extract_e1_features_v2.py`](../../scripts/extract_e1_features_v2.py)  
**Training & Evaluation Script:** [`scripts/train_baselines_v2.py`](../../scripts/train_baselines_v2.py)  
**Tests:** [`tests/test_v2_baselines.py`](../../tests/test_v2_baselines.py) (`19 passed` across full `pytest` suite)

---

## 1. Feature Definitions & Validation (Stage A)

We reused the frozen 56-feature implementation in [`src/lensed_agn/features.py`](../../src/lensed_agn/features.py) (`extract_features`) and [`src/lensed_agn/schema.py`](../../src/lensed_agn/schema.py) (`E1_FEATURE_NAMES`, schema SHA-256 `da1fb555...` verified in [`e1_features_v2_provenance.json`](e1_features_v2_provenance.json)) without modifying any feature definitions:

- **Per-band features (`10` × `5` bands `g, r, i, z, y` = `50` features):**
  - `{band}_background`: finite-pixel median.
  - `{band}_noise_mad`: `1.4826 * MAD` of finite pixels (floored at `max(std, 1e-6)`).
  - `{band}_peak_snr`: `max((image - background) / sigma)`.
  - `{band}_positive_sum`: sum of positive background-subtracted residuals `clip(residual, 0, None)`.
  - `{band}_central_aperture_r2`, `{band}_central_aperture_r5`: sum of `residual` within radius `2.0` and `5.0` px of image center `(20.0, 20.0)`.
  - `{band}_centroid_y_offset`, `{band}_centroid_x_offset`: positive-residual intensity-weighted centroid offset from `(20.0, 20.0)`.
  - `{band}_ellipticity`: `sqrt((iyy - ixx)^2 + 4*iyx^2) / (iyy + ixx + 1e-6)`.
  - `{band}_radial_rms`: `sqrt(iyy + ixx)`.
- **5-band SNR stack features (`6` features, from `stack_snr = mean((image - background)/sigma)`):**
  - `stack_peak_snr`, `detected_peak_count` (5×5 local maxima `>= 3.0`, top 10), `brightest_peak_snr`, `second_peak_snr`, `nearest_peak_to_centre_px`, `first_peak_pair_distance_px`.

**Validation results (`data/processed_v2/e1_features_v2.parquet` & `.csv`):**
- Exactly `4,000` object rows, `0` duplicate `object_id` values.
- Exactly `56` feature columns (`E1_FEATURE_NAMES`), strictly separated from metadata (`object_id`, `pipeline_code`, `pipeline_name`, `class_code`, `label`). No `RA_OBJ`, `DEC_OBJ`, `XCEN`, `YCEN`, `EXTEND`, or filenames enter the model matrix.
- `0` NaN or infinite values; deterministic re-extraction on 20 objects passed bitwise equality (`True`).

---

## 2. Model Configurations & Tie Handling (Stage B)

All models used `random_state = 42` and default class weighting (`class_weight=None` since training splits are 50/50 balanced):

1. **Dummy (`DummyClassifier(strategy="most_frequent")`):** Because training classes `[0, 1]` are tied (`50/50`), `scikit-learn` selects the smallest class label (`0`), predicting constant probability `0.0` for class `1`. F1 threshold optimization is skipped for Dummy.
2. **Logistic Regression:** `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=42))])` — `StandardScaler` fit strictly on the training split.
3. **Extra Trees:** `ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=42)`.
4. **HistGradientBoosting:** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42)`.

---

## 3. Split Details

Fixed object-level splits from `data/interim_v2/splits_v2.json` (`seed = 42`, `70/15/15` stratified within `D1_L`, `D1_N`, `D2_L`, `D2_N`):
- **`MIXED`:** `2,800` train / `600` val / `600` test (`700 / 150 / 150` per group). Test also evaluated separately on `MIXED_D1` (`300` SLSim) and `MIXED_D2` (`300` SIMCT).
- **`D1_TO_D2`:** `1,400` `D1` train / `300` `D1` val / `300` `D2` test.
- **`D2_TO_D1`:** `1,400` `D2` train / `300` `D2` val / `300` `D1` test.

Validation-selected F1 thresholds were chosen strictly on each setting's `val` split. Stratified bootstrap 95% CIs (`1,000` resamples, `seed = 42`) preserved all 4 groups for `MIXED` and both classes (`0/1`) for single-pipeline slices.

---

## 4. Evaluation Metrics & Model Comparison Tables (Stage C)

Full CSV: [`baseline_metrics_table.csv`](baseline_metrics_table.csv) | Full JSON: [`baseline_metrics_summary.json`](baseline_metrics_summary.json)

### 4.1 `MIXED` Overall & Per-Pipeline Breakdown (`n = 600` total; `300` D1, `300` D2)

| Slice | Model | ROC-AUC (95% CI) | AP (95% CI) | F1 @0.50 | BAcc @0.50 | Val Thresh | F1 @Val |
|---|---|---|---|---:|---:|---:|---:|
| `MIXED` | Dummy | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.000 | 0.500 | — | — |
| `MIXED` | Logistic Regression | 0.890 (0.861–0.913) | 0.892 (0.866–0.917) | 0.790 | 0.792 | 0.328 | 0.811 |
| `MIXED` | Extra Trees | 0.922 (0.900–0.939) | 0.922 (0.898–0.941) | 0.833 | 0.827 | 0.475 | 0.835 |
| `MIXED` | HistGradientBoosting | **0.923** (0.901–0.940) | **0.922** (0.900–0.940) | **0.837** | **0.835** | 0.423 | **0.844** |
| `MIXED_D1` | Logistic Regression | 0.935 (0.909–0.961) | 0.937 (0.911–0.963) | 0.850 | 0.853 | 0.328 | 0.858 |
| `MIXED_D1` | Extra Trees | 0.947 (0.921–0.967) | 0.946 (0.918–0.968) | 0.867 | 0.867 | 0.475 | 0.879 |
| `MIXED_D1` | HistGradientBoosting | **0.950** (0.926–0.968) | **0.947** (0.922–0.968) | **0.885** | **0.883** | 0.423 | **0.885** |
| `MIXED_D2` | Logistic Regression | 0.834 (0.789–0.873) | 0.840 (0.792–0.881) | 0.731 | 0.730 | 0.328 | 0.767 |
| `MIXED_D2` | Extra Trees | **0.893** (0.854–0.924) | **0.895** (0.852–0.930) | **0.801** | **0.787** | 0.475 | 0.795 |
| `MIXED_D2` | HistGradientBoosting | 0.889 (0.852–0.923) | 0.893 (0.857–0.925) | 0.789 | **0.787** | 0.423 | **0.805** |

### 4.2 Cross-Pipeline Transfer (`D1_TO_D2` and `D2_TO_D1`, `n = 300` target test objects)

| Setting | Model | ROC-AUC (95% CI) | AP (95% CI) | P / R / F1 @0.50 | BAcc @0.50 | Val Thresh | P / R / F1 @Val |
|---|---|---|---|---|---|---:|---|
| `D1_TO_D2` | Dummy | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.000 / 0.000 / 0.000 | 0.500 | — | — |
| `D1_TO_D2` | Logistic Regression | **0.727** (0.669–0.780) | **0.699** (0.632–0.774) | 0.672 / 0.587 / 0.626 | **0.650** | 0.388 | 0.648 / 0.700 / 0.673 |
| `D1_TO_D2` | Extra Trees | 0.678 (0.610–0.734) | 0.619 (0.559–0.692) | 0.603 / 0.800 / **0.688** | 0.637 | 0.371 | 0.570 / 0.953 / **0.713** |
| `D1_TO_D2` | HistGradientBoosting | 0.702 (0.642–0.757) | 0.686 (0.622–0.757) | 0.659 / 0.567 / 0.609 | 0.637 | 0.239 | 0.608 / 0.733 / 0.665 |
| `D2_TO_D1` | Dummy | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) | 0.000 / 0.000 / 0.000 | 0.500 | — | — |
| `D2_TO_D1` | Logistic Regression | **0.705** (0.645–0.770) | **0.663** (0.601–0.746) | 0.662 / 0.613 / **0.637** | **0.650** | 0.502 | 0.659 / 0.607 / **0.632** |
| `D2_TO_D1` | Extra Trees | 0.600 (0.536–0.660) | 0.650 (0.590–0.709) | 0.675 / 0.373 / 0.481 | 0.597 | 0.484 | 0.667 / 0.400 / 0.500 |
| `D2_TO_D1` | HistGradientBoosting | 0.617 (0.554–0.676) | 0.625 (0.566–0.690) | 0.607 / 0.433 / 0.506 | 0.577 | 0.446 | 0.606 / 0.440 / 0.510 |

---

## 5. Confusion Matrices & Plots

1. **ROC & Precision-Recall Curves:** [`fig1_roc_pr_curves.png`](figures/fig1_roc_pr_curves.png) — Shows strong separation in `MIXED` (AUC `0.890–0.923`) and clear degradation under cross-pipeline transfer (`0.600–0.727`).
2. **ROC-AUC Comparison with 95% CIs:** [`fig2_roc_auc_comparison.png`](figures/fig2_roc_auc_comparison.png) — Highlights the `MIXED_D1` vs `MIXED_D2` gap (`0.950` vs `0.889` for HistGB) and the cross-pipeline drop.
3. **Confusion Matrices at 0.50:** [`fig3_confusion_matrices_t050.png`](figures/fig3_confusion_matrices_t050.png) — Under `D1_TO_D2`, Extra Trees predicts many positives (`79` FP, `120` TP); under `D2_TO_D1`, tree models miss most lenses (`94` FN for Extra Trees, `85` FN for HistGB).

---

## 6. Limitations, Unexpected Results & Next Research Questions

- **Unexpected result 1 — Above-chance cross-pipeline transfer on `raw_v2`:** All learned models transfer above `0.50` (`0.600–0.727` ROC-AUC), whereas historical v1 baselines were at/below chance (`0.417–0.500`). Still, a large **~0.16–0.32 ROC-AUC transfer gap** remains.
- **Unexpected result 2 — Linear model beats tree ensembles cross-pipeline:** `LogisticRegression` achieved the highest cross-pipeline ROC-AUC in both directions (`0.727` `D1->D2`, `0.705` `D2->D1`), outperforming `ExtraTrees` (`0.678` / `0.600`) and `HistGradientBoosting` (`0.702` / `0.617`), even though tree models won on `MIXED` (`0.922–0.923` vs `0.890`).
- **Per-pipeline `MIXED` asymmetry:** `MIXED_D1` (`0.935–0.950`) is consistently easier than `MIXED_D2` (`0.834–0.893`).
- **Next Research Questions:**
  1. How strongly can a pipeline classifier distinguish `D1` from `D2` using the 56 E1 features (Phase 6)?
  2. Which feature groups (background/noise vs brightness/SNR vs shape/peaks) drive the `0.16–0.32` cross-pipeline gap, and why does `LogisticRegression` transfer better than tree models (Phase 6–7)?
  3. How does a small 5-band CNN compare on the exact same `splits_v2.json` partitions (Phase 4 CNN)?
