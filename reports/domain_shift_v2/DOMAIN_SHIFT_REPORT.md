# Phase 6: Domain-Shift Diagnostics Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/processed_v2/e1_features_v2.parquet` (`4,000` objects, `56` E1 features)  
**Splits:** `data/interim_v2/splits_v2.json` (`MIXED`: `2,800` train / `600` val / `600` test)  
**Script:** [`scripts/run_domain_shift_v2.py`](../../scripts/run_domain_shift_v2.py)  
**Tests:** [`tests/test_v2_domain_shift.py`](../../tests/test_v2_domain_shift.py) (`24 passed` across full `pytest` suite)

---

## 1. Research Question & Scope

**Central Question:** *Can we identify which image-derived properties distinguish D1 (SLSim) from D2 (SIMCT), and determine whether those differences behave differently for lensed and non-lensed AGNs?*

This phase is strictly diagnostic (no mitigation, feature removal, or domain adaptation).

---

## 2. Pipeline Classifier Results (Experiment A)

Validation ROC-AUC (`MIXED` val, `n = 600`):
- `DummyClassifier(strategy="most_frequent")`: `0.5000`
- `LogisticRegression` (with `StandardScaler`): `0.9569`
- `ExtraTreesClassifier`: `0.9811`
- **`HistGradientBoostingClassifier` (selected):** **`0.9942`**

Evaluated on untouched `MIXED` test (`1,000`-resample stratified bootstrap 95% CIs):

| Evaluation Subset | `n` (`D1` / `D2`) | ROC-AUC (95% CI) | AP (95% CI) | Acc | P / R / F1 | Confusion Matrix |
|---|---:|---|---:|---:|---|---|
| **Overall** | 600 (300/300) | **0.9935** (0.9888–0.9970) | 0.9943 (0.9903–0.9973) | 0.960 | 0.960 / 0.960 / 0.960 | `[[288, 12], [12, 288]]` |
| **Lens-only** | 300 (150/150) | **0.9936** (0.9868–0.9982) | 0.9943 (0.9885–0.9983) | 0.953 | 0.966 / 0.940 / 0.953 | `[[145, 5], [9, 141]]` |
| **Non-Lens-only** | 300 (150/150) | **0.9946** (0.9874–0.9992) | 0.9954 (0.9900–0.9992) | 0.967 | 0.955 / 0.980 / 0.967 | `[[143, 7], [3, 147]]` |

**Key observation:** Pipeline identity is nearly identically predictable within **both** `Lens-only` (`0.9936`) and `Non-Lens-only` (`0.9946`) subsets, proving that `D1` vs `D2` separability is not an artifact of class composition.

---

## 3. Feature-Level Domain Differences (Experiment B)

Full table: [`experiments/domain_shift_v2/feature_domain_statistics.csv`](../../experiments/domain_shift_v2/feature_domain_statistics.csv).  
Top 10 features by `|Cohen's d|` (`d = (mean_D2 - mean_D1) / pooled_std`) across all `4,000` objects:

| Feature | Group | Cohen's `d` | KS Stat | Wasserstein | KS FDR (BH) |
|---|---|---:|---:|---:|---:|
| `g_radial_rms` | `shape_morphology` | +0.740 | 0.335 | 2.170 | `2.7e-99` |
| `detected_peak_count` | `spatial_peaks` | +0.659 | 0.226 | 0.634 | `6.2e-45` |
| `z_background` | `background_noise` | -0.629 | 0.319 | 0.062 | `1.1e-89` |
| `r_peak_snr` | `brightness_intensity` | -0.541 | 0.423 | 110.440 | `3.9e-159` |
| `g_peak_snr` | `brightness_intensity` | -0.533 | 0.420 | 101.876 | `4.2e-157` |
| `stack_peak_snr` | `brightness_intensity` | -0.522 | 0.422 | 68.978 | `1.4e-158` |
| `brightest_peak_snr` | `brightness_intensity` | -0.522 | 0.422 | 68.978 | `1.4e-158` |
| `y_background` | `background_noise` | -0.520 | 0.364 | 0.100 | `1.7e-117` |
| `y_peak_snr` | `brightness_intensity` | -0.515 | 0.392 | 13.196 | `1.0e-136` |
| `r_radial_rms` | `shape_morphology` | +0.513 | 0.348 | 1.528 | `6.7e-107` |

---

## 4. Permutation Importance & Feature-Group Analysis (Experiments C & D)

- **Top 10 Individual Features (`HistGradientBoosting`, `n_repeats=20`, `MIXED` test):**
  1. `g_central_aperture_r2` (`brightness_intensity`): `0.0698 ± 0.0065`
  2. `y_background` (`background_noise`): `0.0195 ± 0.0024`
  3. `i_noise_mad` (`background_noise`): `0.0194 ± 0.0024`
  4. `z_background` (`background_noise`): `0.0124 ± 0.0018`
  5. `r_noise_mad` (`background_noise`): `0.0108 ± 0.0016`
  6. `g_background` (`background_noise`): `0.0055 ± 0.0010`
  7. `y_noise_mad` (`background_noise`): `0.0040 ± 0.0006`
  8. `r_background` (`background_noise`): `0.0028 ± 0.0007`
  9. `i_central_aperture_r5` (`brightness_intensity`): `0.0020 ± 0.0007`
  10. `z_radial_rms` (`shape_morphology`): `0.0020 ± 0.0006`

- **Joint Group Permutation Importance (ROC-AUC decrease):**

| Feature Group (`n`) | Overall | Lens-only | Non-Lens-only |
|---|---:|---:|---:|
| **`background_noise` (10)** | **0.2375 ± 0.0176** | **0.2927 ± 0.0278** | **0.1614 ± 0.0174** |
| **`brightness_intensity` (23)** | **0.0907 ± 0.0087** | **0.0480 ± 0.0070** | **0.1354 ± 0.0148** |
| `shape_morphology` (10) | 0.0078 ± 0.0013 | 0.0018 ± 0.0010 | 0.0113 ± 0.0024 |
| `spatial_peaks` (13) | 0.0019 ± 0.0006 | 0.0026 ± 0.0011 | -0.0001 ± 0.0004 |

---

## 5. Plots

All plots are saved under `experiments/domain_shift_v2/plots/`:
- `fig1_pipeline_roc_curves.png`
- `fig2_pipeline_confusion_matrices.png`
- `fig3_top20_permutation_importance.png`
- `fig4_top20_cohens_d.png`
- `fig5_class_conditional_distributions.png`
- `fig6_group_permutation_importance.png`

---

## 6. Scientific Interpretation & Next Step (Phase 7)

- **Direct Observations:** `D1` and `D2` are separable at `0.9935` ROC-AUC overall and within both `Lens-only` (`0.9936`) and `Non-Lens-only` (`0.9946`) populations. Jointly permuting `background_noise` causes the largest ROC-AUC drop (`0.2375` overall, `0.2927` lens-only), followed by `brightness_intensity` (`0.0907` overall, `0.1354` non-lens-only).
- **Limitations:** When features are correlated (e.g. `background` and `noise_mad` across bands, or `peak_snr` and `central_aperture`), individual permutation importance spreads credit across correlated proxies, whereas joint group permutation captures group-level reliance. High pipeline-classification importance does not prove that removing a group will improve lens-detection transfer.
- **Recommended Phase 7 Experiment:** Run **feature-group ablation** on the lens-detection task (`MIXED`, `D1_TO_D2`, `D2_TO_D1`)—specifically testing whether removing `background_noise` improves cross-pipeline lens-detection transfer without destroying `MIXED` performance.
