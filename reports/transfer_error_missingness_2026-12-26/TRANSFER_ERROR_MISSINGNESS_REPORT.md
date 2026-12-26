# Transfer Mechanism, Low-FPR Error, and Missing-Band Shortcut Diagnostics (`raw_v3`)

**Generated:** 2026-12-26T14:13:24.529137+00:00  
**Script:** [`scripts/diagnose_transfer_error_missingness.py`](../../scripts/diagnose_transfer_error_missingness.py) (sha256 `3016239c1a720aab312ae45f083f5defbe808b185b3bc7f713a072e25b7b05ce`)  
**Machine-readable output:** [`transfer_error_missingness_results.json`](transfer_error_missingness_results.json)  
**Git commit at generation:** `ad4ae6ed71409db69cdc1584c53c21382a668bc7` (dirty: `True`)

**Trust label: post-hoc exploratory / target-informed diagnostic.** All saved v4/verifier/ensemble models were motivated by earlier v3 retrieval failures; this report diagnoses frozen seed-42 saved predictions and label-conditional feature shifts using target-test labels for description only. It does not select models/thresholds for the prospective January evaluation. Feature-shift statistics and error descriptors are descriptive; no new significance claims are made. Missingness-only classifiers are newly fitted diagnostic probes (five HistGB seeds 42/101/202/303/404; deterministic logistic regression), trained on source splits and evaluated on frozen splits. See `reports/AUDIT_INCONSISTENCIES_2026-12-24.md` and `reports/MODEL_SELECTION_2026-12-24.md` for historical disclosure.

## 1. Scope, inputs, and definitions

- **Feature families:** v3 image-derived `lens_115` (115 features; coarse semantic groups), v4 physics `lens_v4_83` (83 features in seven declared groups), and calibration-free `verifier_13` (13 features). All complete-object tables align on 119,049 objects; v4-verifier combined table is used for candidate error descriptors.
- **Transfer split semantics:** `D1_TO_D2` source train/val = D1 slice of MIXED, target test = D2 slice of MIXED; `D2_TO_D1` is the reverse. Source-target shifts below compare source train vs target test, conditioned on labels (L vs N) for diagnosis only.
- **Shift metrics:** per feature, source L-vs-N effect and target L-vs-N effect are standardized by the *source* class-pooled scale: mean-based scale = pooled source within-class SD; robust scale = mean source within-class IQR (fallback to mean scale/1.0 for near-constant features). `separation_change = |target_effect| - |source_effect|` (negative = weaker class separation in target); `total_shift` = average absolute class-conditional median shift; `common_shift` = shared shift; `differential_shift` = class-dependent shift. `reversal_robust` requires opposite signs with min(|source_effect|, |target_effect|) >= 0.1; `reversal_strong_robust` uses >= 0.25.
- **Operating modes for error inspection (seed-42 saved predictions):** (i) `fpr_1pct_val` = threshold chosen on source-val to achieve FPR <= 1% then applied to target test; (ii) `top_1pct` = label-free top 1% target-test scores (k = max(1, round(0.01 n))); (iii) `source_val_f1` = saved source-validation F1 binary threshold (`pred_val_th`). Models: `lens_115` (v3), `lens_v4_83`, `lens_v4_83_plus_verifier`, standalone `verifier_13`.
- **Missingness-only probes:** features are manifest-only indicators `{n_bands, missing_g, missing_r, missing_i, missing_z, missing_y}` (no photometry/physics). Probe targets are lens label (L=1) and, where both pipelines exist in training, pipeline identity (D2=1). Models: HistGradientBoosting fixed config (max_iter=200, lr=0.05, leaves=31, min_samples_leaf=20) x 5 seeds and standardized logistic regression.
- **Input hashes:** 11 declared inputs hashed (see JSON); saved v4 results are trusted only as committed artifacts, not re-trained here.

## 2. Transfer mechanism and D1/D2 asymmetry

### 2.1 Family-level shift summary

| setting | family | n_features | mean_total_shift_robust | median_total_shift_robust | mean_separation_change_robust | reversal_count_robust | reversal_fraction_robust | mean_common_shift_robust | mean_differential_shift_robust |
|---|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | v3_image | 115 | 0.414 | 0.365 | -0.263 | 9 | 0.078 | 0.335 | 0.238 |
| D1_TO_D2 | v4_physics | 83 | 0.616 | 0.667 | 0.605 | 14 | 0.169 | 0.579 | 0.545 |
| D1_TO_D2 | verifier | 13 | 0.451 | 0.377 | 0.070 | 2 | 0.154 | 0.342 | 0.358 |
| D2_TO_D1 | v3_image | 115 | 0.597 | 0.513 | 0.559 | 10 | 0.087 | 0.472 | 0.380 |
| D2_TO_D1 | v4_physics | 83 | 0.464 | 0.500 | -0.126 | 12 | 0.145 | 0.412 | 0.396 |
| D2_TO_D1 | verifier | 13 | 0.452 | 0.445 | 0.093 | 3 | 0.231 | 0.346 | 0.347 |

- **Asymmetry summary:** median total robust shift for v4 physics features is `0.667` (D1_TO_D2) vs `0.500` (D2_TO_D1); robust reversal fractions are `0.169` vs `0.145`. For v3 image features the corresponding medians are `0.365` vs `0.513` and reversal fractions `0.078` vs `0.087`.
- **Reading:** the hypothesis that the harder direction simply has more feature shift is only partly supported: v4 physics features shift more in `D1_TO_D2`, but v3 image features shift more in `D2_TO_D1`, and separation change differs by family. The asymmetry is mechanism/group-specific rather than a single scalar shift ordering. Family aggregates also mix features with different dynamic ranges, so per-feature and group tables are the primary evidence.

**Group-level shift summary (source vs target class effect magnitudes; robust scale):**

| setting | family | group | n_features | mean_abs_source_effect_robust | mean_abs_target_effect_robust | mean_separation_change_robust | mean_total_shift_robust | median_total_shift_robust | reversal_fraction_robust |
|---|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | v3_image | v3_band_flux_noise | 25 | 0.580 | 0.044 | -0.537 | 0.456 | 0.407 | 0.040 |
| D1_TO_D2 | v3_image | v3_band_morphology | 70 | 0.405 | 0.189 | -0.216 | 0.334 | 0.347 | 0.114 |
| D1_TO_D2 | v3_image | v3_color | 4 | 0.460 | 0.032 | -0.428 | 0.421 | 0.390 | 0.000 |
| D1_TO_D2 | v3_image | v3_pair | 16 | 0.464 | 0.464 | -0.000 | 0.698 | 0.730 | 0.000 |
| D1_TO_D2 | v4_physics | arc | 13 | 0.495 | 0.136 | -0.359 | 0.365 | 0.270 | 0.308 |
| D1_TO_D2 | v4_physics | azimuthal | 12 | 0.095 | 0.155 | 0.060 | 0.126 | 0.102 | 0.250 |
| D1_TO_D2 | v4_physics | detection | 16 | 0.181 | 0.787 | 0.605 | 0.568 | 0.706 | 0.000 |
| D1_TO_D2 | v4_physics | geometry | 10 | 0.020 | 1.339 | 1.319 | 0.680 | 0.897 | 0.100 |
| D1_TO_D2 | v4_physics | map_coherence | 3 | 1.115 | 0.043 | -1.072 | 0.536 | 0.562 | 0.000 |
| D1_TO_D2 | v4_physics | pairs | 21 | 0.000 | 1.914 | 1.914 | 0.957 | 1.000 | 0.000 |
| D1_TO_D2 | v4_physics | scale_texture | 8 | 1.080 | 0.372 | -0.708 | 0.915 | 0.995 | 0.750 |
| D1_TO_D2 | verifier | verifier_arc | 5 | 0.284 | 0.150 | -0.133 | 0.382 | 0.341 | 0.200 |
| D1_TO_D2 | verifier | verifier_peaks_ring | 3 | 0.164 | 0.754 | 0.589 | 0.459 | 0.377 | 0.333 |
| D1_TO_D2 | verifier | verifier_sis | 5 | 0.877 | 0.840 | -0.037 | 0.516 | 0.510 | 0.000 |
| D2_TO_D1 | v3_image | v3_band_flux_noise | 25 | 0.063 | 1.363 | 1.300 | 0.963 | 1.018 | 0.040 |
| D2_TO_D1 | v3_image | v3_band_morphology | 70 | 0.248 | 0.614 | 0.366 | 0.488 | 0.475 | 0.129 |
| D2_TO_D1 | v3_image | v3_color | 4 | 0.053 | 0.771 | 0.718 | 0.610 | 0.638 | 0.000 |
| D2_TO_D1 | v3_image | v3_pair | 16 | 0.299 | 0.507 | 0.209 | 0.501 | 0.397 | 0.000 |
| D2_TO_D1 | v4_physics | arc | 13 | 0.173 | 0.808 | 0.635 | 0.524 | 0.500 | 0.308 |
| D2_TO_D1 | v4_physics | azimuthal | 12 | 0.217 | 0.107 | -0.110 | 0.153 | 0.128 | 0.167 |
| D2_TO_D1 | v4_physics | detection | 16 | 0.445 | 0.392 | -0.053 | 0.523 | 0.500 | 0.000 |
| D2_TO_D1 | v4_physics | geometry | 10 | 0.738 | 0.019 | -0.719 | 0.379 | 0.448 | 0.100 |
| D2_TO_D1 | v4_physics | map_coherence | 3 | 0.074 | 1.707 | 1.632 | 0.816 | 0.821 | 0.000 |
| D2_TO_D1 | v4_physics | pairs | 21 | 0.920 | 0.000 | -0.920 | 0.460 | 0.336 | 0.000 |
| D2_TO_D1 | v4_physics | scale_texture | 8 | 0.233 | 0.868 | 0.634 | 0.697 | 0.723 | 0.625 |
| D2_TO_D1 | verifier | verifier_arc | 5 | 0.174 | 0.656 | 0.482 | 0.598 | 0.445 | 0.400 |
| D2_TO_D1 | verifier | verifier_peaks_ring | 3 | 0.457 | 0.246 | -0.211 | 0.351 | 0.500 | 0.333 |
| D2_TO_D1 | verifier | verifier_sis | 5 | 0.610 | 0.495 | -0.115 | 0.366 | 0.410 | 0.000 |

- **D1_TO_D2 separation-gain groups:** `v4_physics/pairs` |src|=0.00 |tgt|=1.91 dSep=+1.91; `v4_physics/geometry` |src|=0.02 |tgt|=1.34 dSep=+1.32; `v4_physics/detection` |src|=0.18 |tgt|=0.79 dSep=+0.61. **Separation-loss groups:** `v4_physics/map_coherence` |src|=1.12 |tgt|=0.04 dSep=-1.07; `v4_physics/scale_texture` |src|=1.08 |tgt|=0.37 dSep=-0.71; `v3_image/v3_band_flux_noise` |src|=0.58 |tgt|=0.04 dSep=-0.54.
- **D2_TO_D1 separation-gain groups:** `v4_physics/map_coherence` |src|=0.07 |tgt|=1.71 dSep=+1.63; `v3_image/v3_band_flux_noise` |src|=0.06 |tgt|=1.36 dSep=+1.30; `v3_image/v3_color` |src|=0.05 |tgt|=0.77 dSep=+0.72. **Separation-loss groups:** `v4_physics/pairs` |src|=0.92 |tgt|=0.00 dSep=-0.92; `v4_physics/geometry` |src|=0.74 |tgt|=0.02 dSep=-0.72; `verifier/verifier_peaks_ring` |src|=0.46 |tgt|=0.25 dSep=-0.21.
- **Mechanism interpretation:** a large source effect that collapses to near zero in the target (negative `dSep`) means the source-learned class cue is absent/uninformative in the target pipeline; near-zero source effect with large target effect (positive `dSep`) means the target contains class information the source could not teach. Both patterns are visible above and explain why a single-direction transfer can lose or gain ranking depending on which feature groups dominate.

### 2.2 v4 group shift vs saved leave-one-group-out ablation

| setting | group | n_features | full_auc | minus_auc | auc_drop_minus | full_r1 | minus_r1 | r1_drop_minus | only_auc | only_r1 | median_total_shift_robust | reversal_fraction_robust | mean_separation_change_robust |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | detection | 16 | 0.8038 | 0.8064 | -0.0026 | 0.2032 | 0.2076 | -0.0044 | 0.6694 | 0.1366 | 0.706 | 0.000 | 0.605 |
| D1_TO_D2 | pairs | 21 | 0.8038 | 0.7899 | 0.0139 | 0.2032 | 0.1879 | 0.0153 | 0.7413 | 0.1957 | 1.000 | 0.000 | 1.914 |
| D1_TO_D2 | geometry | 10 | 0.8038 | 0.8116 | -0.0078 | 0.2032 | 0.2044 | -0.0012 | 0.6981 | 0.1858 | 0.897 | 0.100 | 1.319 |
| D1_TO_D2 | arc | 13 | 0.8038 | 0.8054 | -0.0016 | 0.2032 | 0.2025 | 0.0007 | 0.6981 | 0.1210 | 0.270 | 0.308 | -0.359 |
| D1_TO_D2 | azimuthal | 12 | 0.8038 | 0.7737 | 0.0301 | 0.2032 | 0.2004 | 0.0028 | 0.5738 | 0.0455 | 0.102 | 0.250 | 0.060 |
| D1_TO_D2 | map_coherence | 3 | 0.8038 | 0.8118 | -0.0080 | 0.2032 | 0.1953 | 0.0079 | 0.5312 | 0.0122 | 0.562 | 0.000 | -1.072 |
| D1_TO_D2 | scale_texture | 8 | 0.8038 | 0.7724 | 0.0314 | 0.2032 | 0.1917 | 0.0115 | 0.6501 | 0.1214 | 0.995 | 0.750 | -0.708 |
| D2_TO_D1 | detection | 16 | 0.8400 | 0.8337 | 0.0064 | 0.2029 | 0.2006 | 0.0023 | 0.7048 | 0.0921 | 0.500 | 0.000 | -0.053 |
| D2_TO_D1 | pairs | 21 | 0.8400 | 0.8281 | 0.0120 | 0.2029 | 0.1826 | 0.0203 | 0.6596 | 0.1396 | 0.336 | 0.000 | -0.920 |
| D2_TO_D1 | geometry | 10 | 0.8400 | 0.8403 | -0.0003 | 0.2029 | 0.2096 | -0.0067 | 0.6563 | 0.0686 | 0.448 | 0.100 | -0.719 |
| D2_TO_D1 | arc | 13 | 0.8400 | 0.8640 | -0.0239 | 0.2029 | 0.1746 | 0.0283 | 0.7304 | 0.1515 | 0.500 | 0.308 | 0.635 |
| D2_TO_D1 | azimuthal | 12 | 0.8400 | 0.8236 | 0.0165 | 0.2029 | 0.1987 | 0.0042 | 0.6352 | 0.0490 | 0.128 | 0.167 | -0.110 |
| D2_TO_D1 | map_coherence | 3 | 0.8400 | 0.8332 | 0.0068 | 0.2029 | 0.2143 | -0.0114 | 0.7014 | 0.0655 | 0.821 | 0.000 | 1.632 |
| D2_TO_D1 | scale_texture | 8 | 0.8400 | 0.8216 | 0.0185 | 0.2029 | 0.1631 | 0.0398 | 0.8377 | 0.1846 | 0.723 | 0.625 | 0.634 |

- **Group rank association (n=7 groups per setting; descriptive only):** Spearman rho between `median_total_shift_robust` and `auc_drop_minus` is `0.143` (p=`0.760`) for D1_TO_D2 and `-0.072` (p=`0.878`) for D2_TO_D1. Between `reversal_fraction_robust` and `r1_drop_minus`: `0.074` (D1_TO_D2) and `0.704` (D2_TO_D1).
- **Caveat:** leave-one-group-out ablation values are reused from committed `reports/lens_physics_v4/summary_ablation.csv` (five seeds, no paired ablation error bars; target-test-informed exploratory); rank correlations across seven groups are descriptive and not a formal causal test.

### 2.3 Most shifted features and direction reversals

| setting | family | group | feature | source_effect_robust | target_effect_robust | separation_change_robust | total_shift_robust | reversal_robust |
|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | v3_image | v3_pair | peak_pair_midpoint_offset | 0.734 | 0.256 | -0.477 | 1.340 | False |
| D1_TO_D2 | v3_image | v3_band_flux_noise | y_background | 0.586 | 0.075 | -0.511 | 1.296 | False |
| D1_TO_D2 | v4_physics | pairs | mg_pair_sep_max | 0.000 | 2.471 | 2.471 | 1.236 | False |
| D1_TO_D2 | v4_physics | geometry | mg_geom_max_sep | 0.000 | 2.471 | 2.471 | 1.236 | False |
| D1_TO_D2 | v4_physics | pairs | mg_allpairs_sed_slope_abs_mean | 0.000 | 2.396 | 2.396 | 1.198 | False |
| D1_TO_D2 | v3_image | v3_pair | peak2_dist_center | 0.000 | 1.694 | 1.694 | 1.180 | False |
| D1_TO_D2 | v4_physics | pairs | mg_pair_sep_mean | 0.000 | 2.280 | 2.280 | 1.140 | False |
| D1_TO_D2 | v4_physics | geometry | mg_geom_mean_sep | 0.000 | 2.267 | 2.267 | 1.133 | False |
| D1_TO_D2 | v4_physics | pairs | mg_toppair_angle_deg | 0.000 | 2.239 | 2.239 | 1.119 | False |
| D1_TO_D2 | v4_physics | detection | mg_top2_to_top1_snr | 0.000 | 2.226 | 2.226 | 1.113 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | i_background | 0.141 | 1.285 | 1.144 | 1.595 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | z_background | 0.165 | 0.961 | 0.797 | 1.569 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | r_peak_snr | 0.037 | 2.152 | 2.115 | 1.568 | False |
| D2_TO_D1 | v4_physics | detection | mg_raw_stack_peak_snr | 0.030 | 2.141 | 2.112 | 1.558 | False |
| D2_TO_D1 | v3_image | v3_pair | peak1_snr | 0.026 | 2.170 | 2.145 | 1.553 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | g_peak_snr | 0.028 | 1.522 | 1.494 | 1.497 | False |
| D2_TO_D1 | v4_physics | detection | mg_stack_peak_snr | 0.001 | 2.233 | 2.232 | 1.472 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | y_peak_snr | 0.013 | 2.899 | 2.886 | 1.443 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | i_peak_snr | 0.033 | 2.229 | 2.196 | 1.427 | False |
| D2_TO_D1 | v3_image | v3_band_flux_noise | r_background | 0.081 | 1.037 | 0.956 | 1.410 | False |

| setting | family | group | feature | source_effect_robust | target_effect_robust | separation_change_robust | total_shift_robust | reversal_strong_robust |
|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | v4_physics | scale_texture | scale_ratio_s2_s1 | 1.169 | -0.271 | -0.898 | 0.965 | True |
| D1_TO_D2 | verifier | verifier_peaks_ring | lmv_ring_radius_cv | 0.493 | -0.261 | -0.232 | 0.377 | True |
| D1_TO_D2 | v4_physics | arc | arc_centroid_offset_rel | 0.506 | -0.221 | -0.286 | 0.364 | False |
| D1_TO_D2 | v4_physics | scale_texture | autocorr_lag3 | 1.677 | -0.205 | -1.472 | 1.056 | False |
| D1_TO_D2 | v4_physics | geometry | mg_geom_centroid_offset | 0.205 | -0.386 | 0.182 | 0.295 | False |
| D1_TO_D2 | v4_physics | scale_texture | scale_ratio_s4_s1 | 1.036 | -0.196 | -0.840 | 1.060 | False |
| D1_TO_D2 | v4_physics | scale_texture | autocorr_lag4 | 1.272 | -0.190 | -1.083 | 0.925 | False |
| D1_TO_D2 | v4_physics | arc | arc_resid_flux_frac | -0.963 | 0.184 | -0.779 | 0.573 | False |
| D1_TO_D2 | v4_physics | scale_texture | autocorr_lag2 | 1.898 | -0.181 | -1.717 | 1.040 | False |
| D1_TO_D2 | v3_image | v3_band_morphology | z_ellipticity | 0.180 | -0.204 | 0.025 | 0.459 | False |
| D2_TO_D1 | verifier | verifier_peaks_ring | lmv_ring_radius_cv | -0.370 | 0.738 | 0.367 | 0.554 | True |
| D2_TO_D1 | v4_physics | arc | arc_centroid_offset_rel | -0.343 | 0.860 | 0.517 | 0.601 | True |
| D2_TO_D1 | v4_physics | arc | arc_resid_flux_frac | 0.260 | -1.418 | 1.157 | 0.839 | True |
| D2_TO_D1 | verifier | verifier_arc | lmv_ell_arc_az_cv | -0.315 | 0.234 | -0.081 | 0.379 | False |
| D2_TO_D1 | v4_physics | arc | arc_tangential_frac | 0.230 | -0.255 | 0.025 | 0.336 | False |
| D2_TO_D1 | v3_image | v3_band_morphology | y_centroid_offset_rel | -0.373 | 0.221 | -0.153 | 0.297 | False |
| D2_TO_D1 | v4_physics | arc | arc_az_cv | -0.205 | 0.199 | -0.006 | 0.239 | False |
| D2_TO_D1 | v3_image | v3_band_morphology | g_centroid_offset_rel | -0.517 | 0.192 | -0.325 | 0.355 | False |
| D2_TO_D1 | v4_physics | geometry | mg_geom_centroid_offset | -0.336 | 0.192 | -0.144 | 0.264 | False |
| D2_TO_D1 | v4_physics | scale_texture | scale_ratio_s2_s1 | -0.182 | 0.783 | 0.601 | 0.648 | False |

- Robust reversals (min |effect| >= 0.1) by setting/family: `{"D1_TO_D2::v3_image": 9, "D1_TO_D2::v4_physics": 14, "D1_TO_D2::verifier": 2, "D2_TO_D1::v3_image": 10, "D2_TO_D1::v4_physics": 12, "D2_TO_D1::verifier": 3}`. Strong reversals (>= 0.25): `{"D1_TO_D2::v3_image": 0, "D1_TO_D2::v4_physics": 1, "D1_TO_D2::verifier": 1, "D2_TO_D1::v3_image": 0, "D2_TO_D1::v4_physics": 2, "D2_TO_D1::verifier": 1}`. Features with large common shifts but preserved class separation are absolute-offset differences; reversals and separation loss indicate class-conditional mechanism changes that can invert ranking.

## 3. Low-FPR, top-k, and source-threshold error analysis (seed 42)

Binary error counts for each setting/model/operating mode. `threshold/k` shows the probability threshold or top-k budget; `source_fpr/tpr` are validation operating coordinates for threshold modes. `source_val_f1` uses the saved validation-F1 decision column.

### 3.1 MIXED

| model | mode | threshold_or_k | n_flagged | tp | fp | fn | tn | recall | false_positive_rate | precision | flag_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lens_115 | fpr_1pct_val | 0.8730 | 6,572 | 6,490 | 82 | 2,451 | 8,836 | 0.7259 | 0.0092 | 0.9875 | 0.3680 |
| lens_115 | top_1pct | k=179 | 179 | 179 | 0 | 8,762 | 8,918 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_115 | source_val_f1 | 0.5239 | 8,971 | 8,295 | 676 | 646 | 8,242 | 0.9277 | 0.0758 | 0.9246 | 0.5023 |
| lens_v4_83 | fpr_1pct_val | 0.8813 | 5,772 | 5,704 | 68 | 3,237 | 8,850 | 0.6380 | 0.0076 | 0.9882 | 0.3232 |
| lens_v4_83 | top_1pct | k=179 | 179 | 179 | 0 | 8,762 | 8,918 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83 | source_val_f1 | 0.4983 | 9,184 | 8,301 | 883 | 640 | 8,035 | 0.9284 | 0.0990 | 0.9039 | 0.5143 |
| lens_v4_83_plus_verifier | fpr_1pct_val | 0.8788 | 6,088 | 6,000 | 88 | 2,941 | 8,830 | 0.6711 | 0.0099 | 0.9855 | 0.3409 |
| lens_v4_83_plus_verifier | top_1pct | k=179 | 179 | 179 | 0 | 8,762 | 8,918 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83_plus_verifier | source_val_f1 | 0.5108 | 9,080 | 8,290 | 790 | 651 | 8,128 | 0.9272 | 0.0886 | 0.9130 | 0.5084 |
| verifier_13 | fpr_1pct_val | 0.8882 | 4,133 | 4,044 | 89 | 4,897 | 8,829 | 0.4523 | 0.0100 | 0.9785 | 0.2314 |
| verifier_13 | top_1pct | k=179 | 179 | 179 | 0 | 8,762 | 8,918 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| verifier_13 | source_val_f1 | 0.4372 | 9,420 | 7,805 | 1,615 | 1,136 | 7,303 | 0.8729 | 0.1811 | 0.8286 | 0.5275 |

### 3.2 D1_TO_D2

| model | mode | threshold_or_k | n_flagged | tp | fp | fn | tn | recall | false_positive_rate | precision | flag_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lens_115 | fpr_1pct_val | 0.8645 | 3,102 | 2,293 | 809 | 2,155 | 3,645 | 0.5155 | 0.1816 | 0.7392 | 0.3485 |
| lens_115 | top_1pct | k=89 | 89 | 86 | 3 | 4,362 | 4,451 | 0.0193 | 0.0007 | 0.9663 | 0.0100 |
| lens_115 | source_val_f1 | 0.5341 | 5,696 | 3,581 | 2,115 | 867 | 2,339 | 0.8051 | 0.4749 | 0.6287 | 0.6399 |
| lens_v4_83 | fpr_1pct_val | 0.9010 | 4,045 | 3,055 | 990 | 1,393 | 3,464 | 0.6868 | 0.2223 | 0.7553 | 0.4544 |
| lens_v4_83 | top_1pct | k=89 | 89 | 89 | 0 | 4,359 | 4,454 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83 | source_val_f1 | 0.4998 | 6,644 | 4,018 | 2,626 | 430 | 1,828 | 0.9033 | 0.5896 | 0.6048 | 0.7463 |
| lens_v4_83_plus_verifier | fpr_1pct_val | 0.9076 | 3,742 | 2,867 | 875 | 1,581 | 3,579 | 0.6446 | 0.1965 | 0.7662 | 0.4204 |
| lens_v4_83_plus_verifier | top_1pct | k=89 | 89 | 89 | 0 | 4,359 | 4,454 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83_plus_verifier | source_val_f1 | 0.5362 | 6,400 | 3,951 | 2,449 | 497 | 2,005 | 0.8883 | 0.5498 | 0.6173 | 0.7189 |
| verifier_13 | fpr_1pct_val | 0.9329 | 1,482 | 1,310 | 172 | 3,138 | 4,282 | 0.2945 | 0.0386 | 0.8839 | 0.1665 |
| verifier_13 | top_1pct | k=89 | 89 | 89 | 0 | 4,359 | 4,454 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| verifier_13 | source_val_f1 | 0.4553 | 5,609 | 3,499 | 2,110 | 949 | 2,344 | 0.7866 | 0.4737 | 0.6238 | 0.6301 |

### 3.3 D2_TO_D1

| model | mode | threshold_or_k | n_flagged | tp | fp | fn | tn | recall | false_positive_rate | precision | flag_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lens_115 | fpr_1pct_val | 0.8728 | 2,954 | 2,717 | 237 | 1,776 | 4,227 | 0.6047 | 0.0531 | 0.9198 | 0.3298 |
| lens_115 | top_1pct | k=90 | 90 | 90 | 0 | 4,403 | 4,464 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_115 | source_val_f1 | 0.4685 | 4,912 | 3,868 | 1,044 | 625 | 3,420 | 0.8609 | 0.2339 | 0.7875 | 0.5484 |
| lens_v4_83 | fpr_1pct_val | 0.8725 | 1,679 | 1,555 | 124 | 2,938 | 4,340 | 0.3461 | 0.0278 | 0.9261 | 0.1875 |
| lens_v4_83 | top_1pct | k=90 | 90 | 90 | 0 | 4,403 | 4,464 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83 | source_val_f1 | 0.4779 | 3,724 | 3,045 | 679 | 1,448 | 3,785 | 0.6777 | 0.1521 | 0.8177 | 0.4158 |
| lens_v4_83_plus_verifier | fpr_1pct_val | 0.8697 | 1,924 | 1,784 | 140 | 2,709 | 4,324 | 0.3971 | 0.0314 | 0.9272 | 0.2148 |
| lens_v4_83_plus_verifier | top_1pct | k=90 | 90 | 90 | 0 | 4,403 | 4,464 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| lens_v4_83_plus_verifier | source_val_f1 | 0.4647 | 4,099 | 3,316 | 783 | 1,177 | 3,681 | 0.7380 | 0.1754 | 0.8090 | 0.4576 |
| verifier_13 | fpr_1pct_val | 0.8841 | 1,855 | 1,555 | 300 | 2,938 | 4,164 | 0.3461 | 0.0672 | 0.8383 | 0.2071 |
| verifier_13 | top_1pct | k=90 | 90 | 90 | 0 | 4,403 | 4,464 | 0.0200 | 0.0000 | 1.0000 | 0.0100 |
| verifier_13 | source_val_f1 | 0.4378 | 4,985 | 3,444 | 1,541 | 1,049 | 2,923 | 0.7665 | 0.3452 | 0.6909 | 0.5565 |

- **Source-threshold transfer failure:** at the saved validation-F1 threshold, target FPR is far above 1% for every setting/model (see `source_val_f1` rows), confirming that balanced held-out precision/recall at the saved threshold is not a deployable operating point under pipeline shift. The source-val-selected 1%-FPR threshold is the appropriate low-FPR retrieval comparison; even it transfers with reduced recall and imperfect target FPR.

### 3.4 FP/FN structural descriptors for v4 candidates

**D1_TO_D2 — `lens_v4_83` at `fpr_1pct_val` (median per outcome; robust FP-vs-TP / FN-vs-TN contrast)**

| feature | n_tp | median_tp | n_fp | median_fp | contrast_fp_vs_tp | n_fn | median_fn | n_tn | median_tn | contrast_fn_vs_tn |
|---|---|---|---|---|---|---|---|---|---|---|
| lmv_n_peaks | 3,055 | 2.0000 | 990 | 2.0000 | 0.00 | 1,393 | 2.0000 | 3,464 | 1.0000 | 1.00 |
| lmv_sis_evidence | 3,055 | 0.8535 | 990 | 0.7862 | -0.16 | 1,393 | 0.7024 | 3,464 | 0.0000 | 0.85 |
| lmv_pair_opposition | 3,055 | 0.0000 | 990 | 0.0000 | 0.00 | 1,393 | 0.0000 | 3,464 | 0.0000 | 0.00 |
| lmv_ring_radius_cv | 3,055 | 0.5780 | 990 | 0.8012 | 0.58 | 1,393 | 0.5804 | 3,464 | 0.7176 | -0.28 |
| lmv_ell_arc_flux_frac | 3,055 | 0.6567 | 990 | 0.6758 | 0.15 | 1,393 | 0.6215 | 3,464 | 0.6675 | -0.29 |
| lmv_ell_arc_corr_mean | 3,055 | 0.9028 | 990 | 0.9163 | 0.10 | 1,393 | 0.8445 | 3,464 | 0.8776 | -0.15 |
| arc_resid_flux_frac | 3,055 | 0.2767 | 990 | 0.2347 | -0.46 | 1,393 | 0.2992 | 3,464 | 0.2581 | 0.32 |
| arc_az_cv | 3,055 | 0.9682 | 990 | 1.2077 | 0.37 | 1,393 | 0.9264 | 3,464 | 1.0793 | -0.19 |
| az_fourier_m2_coh | 3,055 | 0.1952 | 990 | 0.2545 | 0.34 | 1,393 | 0.2320 | 3,464 | 0.2321 | -0.00 |

**D2_TO_D1 — `lens_v4_83` at `fpr_1pct_val` (median per outcome; robust FP-vs-TP / FN-vs-TN contrast)**

| feature | n_tp | median_tp | n_fp | median_fp | contrast_fp_vs_tp | n_fn | median_fn | n_tn | median_tn | contrast_fn_vs_tn |
|---|---|---|---|---|---|---|---|---|---|---|
| lmv_n_peaks | 1,555 | 2.0000 | 124 | 2.0000 | 0.00 | 2,938 | 1.0000 | 4,340 | 1.0000 | 0.00 |
| lmv_sis_evidence | 1,555 | 0.8628 | 124 | 0.9809 | 0.24 | 2,938 | 0.0000 | 4,340 | 0.0000 | 0.00 |
| lmv_pair_opposition | 1,555 | 0.0000 | 124 | 0.3822 | 1.14 | 2,938 | 0.0000 | 4,340 | 0.0000 | 0.00 |
| lmv_ring_radius_cv | 1,555 | 0.2774 | 124 | 0.2592 | -0.04 | 2,938 | 1.0000 | 4,340 | 0.3773 | 1.51 |
| lmv_ell_arc_flux_frac | 1,555 | 0.5207 | 124 | 0.5791 | 0.28 | 2,938 | 0.5055 | 4,340 | 0.5492 | -0.16 |
| lmv_ell_arc_corr_mean | 1,555 | 0.9737 | 124 | 0.9005 | -0.64 | 2,938 | 0.9499 | 4,340 | 0.7838 | 0.54 |
| arc_resid_flux_frac | 1,555 | 0.2289 | 124 | 0.3678 | 1.31 | 2,938 | 0.2074 | 4,340 | 0.3723 | -0.94 |
| arc_az_cv | 1,555 | 1.0762 | 124 | 1.3386 | 0.48 | 2,938 | 1.4779 | 4,340 | 1.1114 | 0.31 |
| az_fourier_m2_coh | 1,555 | 0.1554 | 124 | 0.4188 | 1.27 | 2,938 | 0.2266 | 4,340 | 0.2079 | 0.06 |

- **Lens-like descriptor reading:** a negative `contrast_fp_vs_tp` means false positives have lower median descriptor values than true positives (weaker arc/ring/SIS evidence), whereas a near-zero contrast means FP candidates look structurally similar to TPs. Positive `contrast_fn_vs_tn` means missed lenses still have higher medians than non-lens TNs. Use the table to separate 'lens-like false positives' from 'weak-signal misses'; this is descriptive seed-42 evidence, not a new classifier.

### 3.5 Highest-scoring FP and missed-positive examples

**D1_TO_D2 — `lens_v4_83_plus_verifier`, top-10 highest-scoring FPs and missed positives at `fpr_1pct_val`**

| example_type | object_id | pipeline_code | class_code | label | prob | score_rank_desc | threshold | features_summary |
|---|---|---|---|---|---|---|---|---|
| FP_example | D2_N02027273 | D2 | N | 0 | 0.9966 | 285 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=0.98; lmv_arc_flux=0.60; lmv_arc_corr=0.98; arc_resid=0.201 |
| FP_example | D2_N02040388 | D2 | N | 0 | 0.9962 | 323 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.89; lmv_arc_flux=0.74; lmv_arc_corr=0.96; arc_resid=0.258 |
| FP_example | D2_N02021738 | D2 | N | 0 | 0.9956 | 383 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.58; lmv_arc_flux=0.76; lmv_arc_corr=0.97; arc_resid=0.283 |
| FP_example | D2_N02037906 | D2 | N | 0 | 0.9955 | 399 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.65; lmv_arc_flux=0.73; lmv_arc_corr=0.94; arc_resid=0.198 |
| FP_example | D2_N02022594 | D2 | N | 0 | 0.9954 | 412 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=0.79; lmv_arc_flux=0.83; lmv_arc_corr=0.97; arc_resid=0.204 |
| FP_example | D2_N02021235 | D2 | N | 0 | 0.9952 | 434 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.57; lmv_arc_corr=0.94; arc_resid=0.185 |
| FP_example | D2_N02043140 | D2 | N | 0 | 0.9948 | 469 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.61; lmv_arc_corr=0.89; arc_resid=0.130 |
| FP_example | D2_N02022939 | D2 | N | 0 | 0.9947 | 477 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.63; lmv_arc_flux=0.71; lmv_arc_corr=0.96; arc_resid=0.205 |
| FP_example | D2_N02031022 | D2 | N | 0 | 0.9932 | 609 | 0.9076 | lmv_n_peaks=4.00; lmv_sis_ev=0.74; lmv_arc_flux=0.65; lmv_arc_corr=0.93; arc_resid=0.161 |
| FP_example | D2_N02024849 | D2 | N | 0 | 0.9932 | 612 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.59; lmv_arc_corr=0.95; arc_resid=0.180 |
| FN_example | D2_L02045923 | D2 | L | 1 | 0.9075 | 3,744 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.94; lmv_arc_flux=0.66; lmv_arc_corr=0.76; arc_resid=0.263 |
| FN_example | D2_L02017082 | D2 | L | 1 | 0.9072 | 3,746 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=0.57; lmv_arc_flux=0.68; lmv_arc_corr=0.90; arc_resid=0.245 |
| FN_example | D2_L02048817 | D2 | L | 1 | 0.9072 | 3,747 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.61; lmv_arc_flux=0.62; lmv_arc_corr=0.90; arc_resid=0.234 |
| FN_example | D2_L02033549 | D2 | L | 1 | 0.9072 | 3,749 | 0.9076 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.67; lmv_arc_corr=0.46; arc_resid=0.352 |
| FN_example | D2_L02021620 | D2 | L | 1 | 0.9070 | 3,750 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.70; lmv_arc_corr=0.77; arc_resid=0.305 |
| FN_example | D2_L02042808 | D2 | L | 1 | 0.9068 | 3,751 | 0.9076 | lmv_n_peaks=3.00; lmv_sis_ev=0.97; lmv_arc_flux=0.73; lmv_arc_corr=0.76; arc_resid=0.308 |
| FN_example | D2_L02038084 | D2 | L | 1 | 0.9066 | 3,754 | 0.9076 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.59; lmv_arc_corr=0.94; arc_resid=0.142 |
| FN_example | D2_L02006495 | D2 | L | 1 | 0.9063 | 3,756 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=0.99; lmv_arc_flux=0.60; lmv_arc_corr=0.98; arc_resid=0.359 |
| FN_example | D2_L02049149 | D2 | L | 1 | 0.9063 | 3,758 | 0.9076 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.58; lmv_arc_corr=0.70; arc_resid=0.305 |
| FN_example | D2_L02010025 | D2 | L | 1 | 0.9060 | 3,761 | 0.9076 | lmv_n_peaks=2.00; lmv_sis_ev=0.63; lmv_arc_flux=0.56; lmv_arc_corr=0.93; arc_resid=0.241 |

**D2_TO_D1 — `lens_v4_83_plus_verifier`, top-10 highest-scoring FPs and missed positives at `fpr_1pct_val`**

| example_type | object_id | pipeline_code | class_code | label | prob | score_rank_desc | threshold | features_summary |
|---|---|---|---|---|---|---|---|---|
| FP_example | D1_N00027493 | D1 | N | 0 | 0.9925 | 387 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.96; lmv_arc_flux=0.46; lmv_arc_corr=0.96; arc_resid=0.283 |
| FP_example | D1_N00023233 | D1 | N | 0 | 0.9922 | 398 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.94; lmv_arc_flux=0.59; lmv_arc_corr=0.98; arc_resid=0.331 |
| FP_example | D1_N00028639 | D1 | N | 0 | 0.9917 | 415 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.97; lmv_arc_flux=0.65; lmv_arc_corr=0.96; arc_resid=0.375 |
| FP_example | D1_N00021693 | D1 | N | 0 | 0.9874 | 534 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.41; lmv_arc_corr=0.97; arc_resid=0.249 |
| FP_example | D1_N00028629 | D1 | N | 0 | 0.9870 | 549 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.97; lmv_arc_flux=0.56; lmv_arc_corr=0.91; arc_resid=0.342 |
| FP_example | D1_N00027362 | D1 | N | 0 | 0.9869 | 550 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.96; lmv_arc_flux=0.49; lmv_arc_corr=0.94; arc_resid=0.292 |
| FP_example | D1_N00020864 | D1 | N | 0 | 0.9863 | 565 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.92; lmv_arc_flux=0.54; lmv_arc_corr=0.98; arc_resid=0.313 |
| FP_example | D1_N00021671 | D1 | N | 0 | 0.9840 | 628 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.98; lmv_arc_flux=0.48; lmv_arc_corr=0.97; arc_resid=0.297 |
| FP_example | D1_N00025467 | D1 | N | 0 | 0.9828 | 662 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.96; lmv_arc_flux=0.46; lmv_arc_corr=0.96; arc_resid=0.286 |
| FP_example | D1_N00023245 | D1 | N | 0 | 0.9828 | 663 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=1.00; lmv_arc_flux=0.60; lmv_arc_corr=0.95; arc_resid=0.384 |
| FN_example | D1_L00000836 | D1 | L | 1 | 0.8697 | 1,925 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.39; lmv_arc_corr=0.95; arc_resid=0.160 |
| FN_example | D1_L00049080 | D1 | L | 1 | 0.8696 | 1,926 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.37; lmv_arc_corr=0.99; arc_resid=0.244 |
| FN_example | D1_L00001492 | D1 | L | 1 | 0.8694 | 1,927 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.83; lmv_arc_flux=0.65; lmv_arc_corr=0.98; arc_resid=0.339 |
| FN_example | D1_L00011290 | D1 | L | 1 | 0.8691 | 1,929 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.42; lmv_arc_corr=0.89; arc_resid=0.227 |
| FN_example | D1_L00049368 | D1 | L | 1 | 0.8685 | 1,931 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.31; lmv_arc_corr=0.98; arc_resid=0.116 |
| FN_example | D1_L00037638 | D1 | L | 1 | 0.8684 | 1,932 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.51; lmv_arc_corr=0.97; arc_resid=0.100 |
| FN_example | D1_L00021439 | D1 | L | 1 | 0.8684 | 1,933 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.81; lmv_arc_flux=0.52; lmv_arc_corr=0.98; arc_resid=0.280 |
| FN_example | D1_L00014550 | D1 | L | 1 | 0.8683 | 1,934 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.47; lmv_arc_corr=0.92; arc_resid=0.161 |
| FN_example | D1_L00021594 | D1 | L | 1 | 0.8683 | 1,935 | 0.8697 | lmv_n_peaks=2.00; lmv_sis_ev=0.88; lmv_arc_flux=0.73; lmv_arc_corr=0.97; arc_resid=0.311 |
| FN_example | D1_L00037951 | D1 | L | 1 | 0.8681 | 1,936 | 0.8697 | lmv_n_peaks=1.00; lmv_sis_ev=0.00; lmv_arc_flux=0.44; lmv_arc_corr=0.98; arc_resid=0.047 |

Full examples for all settings/models/modes (top 10 FP + top 10 FN each) are in [`error_examples.csv`](error_examples.csv).

### 3.6 Rescued and lost positives vs `lens_115`

| setting | candidate | n_positive | ref_tp | cand_tp | shared_tp | rescued_positive | lost_positive | net_positive_change | ref_fp | cand_fp | new_fp | removed_fp | net_fp_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | lens_v4_83 | 4,448 | 2,293 | 3,055 | 1,977 | 1,078 | 316 | 762 | 809 | 990 | 608 | 427 | 181 |
| D1_TO_D2 | lens_v4_83_plus_verifier | 4,448 | 2,293 | 2,867 | 1,890 | 977 | 403 | 574 | 809 | 875 | 540 | 474 | 66 |
| D1_TO_D2 | verifier_13 | 4,448 | 2,293 | 1,310 | 893 | 417 | 1,400 | -983 | 809 | 172 | 108 | 745 | -637 |
| D2_TO_D1 | lens_v4_83 | 4,493 | 2,717 | 1,555 | 1,453 | 102 | 1,264 | -1,162 | 237 | 124 | 39 | 152 | -113 |
| D2_TO_D1 | lens_v4_83_plus_verifier | 4,493 | 2,717 | 1,784 | 1,674 | 110 | 1,043 | -933 | 237 | 140 | 46 | 143 | -97 |
| D2_TO_D1 | verifier_13 | 4,493 | 2,717 | 1,555 | 1,366 | 189 | 1,351 | -1,162 | 237 | 300 | 224 | 161 | 63 |

Rescued-vs-lost positive descriptor contrasts (median difference divided by pooled IQR; negative means rescued objects have lower median than lost objects; n_rescued/n_lost in CSV):

| setting | candidate | feature | n_rescued | n_lost | median_rescued | median_lost | median_shared_tp | contrast_rescued_vs_lost |
|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | lens_v4_83 | lmv_ell_arc_coverage | 1,078 | 316 | 0.8125 | 0.9375 | 0.8750 | -0.40 |
| D1_TO_D2 | lens_v4_83 | lmv_sis_evidence | 1,078 | 316 | 0.8486 | 0.6292 | 0.8567 | 0.35 |
| D1_TO_D2 | lens_v4_83 | mg_achromatic_pair_frac | 1,078 | 316 | 0.3333 | 0.0000 | 0.5000 | 0.33 |
| D1_TO_D2 | lens_v4_83 | arc_az_cv | 1,078 | 316 | 0.9919 | 0.8121 | 0.9571 | 0.31 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lmv_sis_evidence | 977 | 403 | 0.8617 | 0.6088 | 0.8643 | 0.41 |
| D1_TO_D2 | lens_v4_83_plus_verifier | arc_az_cv | 977 | 403 | 0.9979 | 0.7962 | 0.9626 | 0.36 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lmv_ell_arc_az_cv | 977 | 403 | 0.5940 | 0.4724 | 0.5149 | 0.36 |
| D1_TO_D2 | lens_v4_83_plus_verifier | mg_achromatic_pair_frac | 977 | 403 | 0.3333 | 0.0000 | 0.5000 | 0.33 |
| D1_TO_D2 | verifier_13 | lmv_sis4_rms_norm | 417 | 1,400 | 0.1392 | 0.4381 | 0.1361 | -2.49 |
| D1_TO_D2 | verifier_13 | mg_pairs_valid_count | 417 | 1,400 | 6.0000 | 1.0000 | 3.0000 | 1.67 |
| D1_TO_D2 | verifier_13 | mg_geom_n_matched | 417 | 1,400 | 4.0000 | 2.0000 | 3.0000 | 1.33 |
| D1_TO_D2 | verifier_13 | lmv_n_peaks | 417 | 1,400 | 4.0000 | 2.0000 | 3.0000 | 1.33 |
| D2_TO_D1 | lens_v4_83 | lmv_sis_evidence | 102 | 1,264 | 0.9316 | 0.0000 | 0.8522 | 6.07 |
| D2_TO_D1 | lens_v4_83 | lmv_sis4_rms_norm | 102 | 1,264 | 0.1230 | 0.4334 | 0.1123 | -2.80 |
| D2_TO_D1 | lens_v4_83 | lmv_sis4_theta_e | 102 | 1,264 | 9.8838 | 11.3279 | 6.0388 | -1.62 |
| D2_TO_D1 | lens_v4_83 | lmv_sis3_rms_norm | 102 | 1,264 | 0.1346 | 0.4975 | 0.0875 | -1.23 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lmv_sis4_theta_e | 110 | 1,043 | 9.8838 | 7.8811 | 6.0388 | 2.25 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lmv_sis_evidence | 110 | 1,043 | 0.8964 | 0.0000 | 0.7265 | 1.22 |
| D2_TO_D1 | lens_v4_83_plus_verifier | mg_pairs_valid_count | 110 | 1,043 | 1.0000 | 0.0000 | 1.0000 | 1.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | mg_geom_n_matched | 110 | 1,043 | 2.0000 | 1.0000 | 2.0000 | 1.00 |
| D2_TO_D1 | verifier_13 | arc_resid_flux_frac | 189 | 1,351 | 0.0798 | 0.2209 | 0.2003 | -1.53 |
| D2_TO_D1 | verifier_13 | map_crossband_corr_mean | 189 | 1,351 | 1.0000 | 1.0000 | 1.0000 | 1.07 |
| D2_TO_D1 | verifier_13 | lmv_ell_arc_az_cv | 189 | 1,351 | 0.2161 | 0.5212 | 0.3673 | -1.04 |
| D2_TO_D1 | verifier_13 | az_fourier_m2_coh | 189 | 1,351 | 0.0904 | 0.2285 | 0.1374 | -0.86 |

- **Rescue/loss reading:** `lens_v4_83` and `+verifier` gain many more positives than they lose in D1_TO_D2 at the low-FPR operating point, while changes in D2_TO_D1 depend on the candidate; the per-object CSV and feature contrasts show whether rescued objects are those with stronger structural descriptors invisible to v3 image features, and whether lost positives differ systematically.

## 4. Missing-band and missingness shortcut audit

### 4.1 Missingness by pipeline/class stratum

| stratum | n_objects | n_complete | n_incomplete | incomplete_fraction | mean_n_bands | missing_g_fraction | missing_r_fraction | missing_i_fraction | missing_z_fraction | missing_y_fraction |
|---|---|---|---|---|---|---|---|---|---|---|
| D1_L | 50,000 | 29,950 | 20,050 | 0.4010 | 4.512 | 0.0967 | 0.0971 | 0.0989 | 0.0984 | 0.0971 |
| D1_N | 50,000 | 29,759 | 20,241 | 0.4048 | 4.506 | 0.0997 | 0.0989 | 0.1003 | 0.0965 | 0.0988 |
| D2_L | 49,998 | 29,648 | 20,350 | 0.4070 | 4.506 | 0.1005 | 0.0989 | 0.0980 | 0.0971 | 0.0999 |
| D2_N | 49,998 | 29,692 | 20,306 | 0.4061 | 4.503 | 0.0971 | 0.1009 | 0.1002 | 0.0997 | 0.0990 |
| ALL | 199,996 | 119,049 | 80,947 | 0.4047 | 4.507 | 0.0985 | 0.0989 | 0.0994 | 0.0979 | 0.0987 |

### 4.2 Mask-pattern distribution and dataset/class distances

| band_mask | missing_bands | n_total | n_D1_L | n_D1_N | n_D2_L | n_D2_N | frac_D1_L | frac_D1_N | frac_D2_L | frac_D2_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 31 |  | 119,049 | 29,950 | 29,759 | 29,648 | 29,692 | 0.5990 | 0.5952 | 0.5930 | 0.5939 |
| 27 | i | 13,104 | 3,297 | 3,270 | 3,258 | 3,279 | 0.0659 | 0.0654 | 0.0652 | 0.0656 |
| 15 | y | 13,029 | 3,212 | 3,264 | 3,300 | 3,253 | 0.0642 | 0.0653 | 0.0660 | 0.0651 |
| 29 | r | 13,003 | 3,193 | 3,255 | 3,263 | 3,292 | 0.0639 | 0.0651 | 0.0653 | 0.0658 |
| 30 | g | 12,932 | 3,214 | 3,245 | 3,328 | 3,145 | 0.0643 | 0.0649 | 0.0666 | 0.0629 |
| 23 | z | 12,866 | 3,216 | 3,167 | 3,225 | 3,258 | 0.0643 | 0.0633 | 0.0645 | 0.0652 |
| 26 | g,i | 1,471 | 341 | 399 | 361 | 370 | 0.0068 | 0.0080 | 0.0072 | 0.0074 |
| 14 | g,y | 1,454 | 372 | 376 | 369 | 337 | 0.0074 | 0.0075 | 0.0074 | 0.0067 |
| 21 | r,z | 1,454 | 398 | 357 | 344 | 355 | 0.0080 | 0.0071 | 0.0069 | 0.0071 |
| 13 | r,y | 1,446 | 341 | 346 | 377 | 382 | 0.0068 | 0.0069 | 0.0075 | 0.0076 |

Top 10 masks shown; full 32-row table in `missingness_mask_distribution.csv`.

| group_a | group_b | total_variation | jensen_shannon_divergence_bits |
|---|---|---|---|
| D1_L | D1_N | 0.0070 | 0.0002 |
| D2_L | D2_N | 0.0059 | 0.0002 |
| D1_L | D2_L | 0.0100 | 0.0003 |
| D1_N | D2_N | 0.0059 | 0.0002 |
| D1 | D2 | 0.0060 | 0.0001 |
| L | N | 0.0040 | 0.0001 |
| D1_L | D1 | 0.0035 | 0.0000 |
| D1_L | D2_N | 0.0093 | 0.0002 |

### 4.3 Chi-square association tests (descriptive; large N)

| test | comparison | n | table_rows | table_cols | chi2 | dof | p_value | cramers_v |
|---|---|---|---|---|---|---|---|---|
| class_vs_missing_any | L vs N / all objects | 199,996 | 2 | 2 | 0.45 | 1 | 0.5031 | 0.0015 |
| class_vs_missing_any | L vs N / D1 only | 100,000 | 2 | 2 | 1.52 | 1 | 0.2182 | 0.0039 |
| class_vs_missing_any | L vs N / D2 only | 99,996 | 2 | 2 | 0.08 | 1 | 0.7770 | 0.0009 |
| pipeline_vs_missing_any | D1 vs D2 / all objects | 199,996 | 2 | 2 | 2.79 | 1 | 0.0949 | 0.0037 |
| pipeline_vs_missing_any | D1 vs D2 / L only | 99,998 | 2 | 2 | 3.76 | 1 | 0.0526 | 0.0061 |
| pipeline_vs_missing_any | D1 vs D2 / N only | 99,998 | 2 | 2 | 0.18 | 1 | 0.6717 | 0.0013 |
| class_vs_band_mask | L vs N / all objects (32 masks) | 199,996 | 2 | 31 | 20.75 | 30 | 0.8954 | 0.0102 |
| class_vs_band_mask | L vs N / D1 only (32 masks) | 100,000 | 2 | 31 | 21.77 | 30 | 0.8622 | 0.0148 |
| class_vs_band_mask | L vs N / D2 only (32 masks) | 99,996 | 2 | 31 | 25.35 | 30 | 0.7080 | 0.0159 |
| pipeline_vs_band_mask | D1 vs D2 / all objects (32 masks) | 199,996 | 2 | 31 | 32.68 | 30 | 0.3365 | 0.0128 |
| stratum_vs_band_mask | D1_L/D1_N/D2_L/D2_N / 32 masks | 199,996 | 4 | 31 | 79.33 | 90 | 0.7821 | 0.0115 |
| stratum_vs_n_bands | D1_L/D1_N/D2_L/D2_N / n_bands=1..5 | 199,996 | 4 | 5 | 17.84 | 12 | 0.1206 | 0.0055 |
| class_vs_n_bands | L vs N / all objects (n_bands=1..5) | 199,996 | 2 | 5 | 3.99 | 4 | 0.4076 | 0.0045 |
| pipeline_vs_n_bands | D1 vs D2 / all objects (n_bands=1..5) | 199,996 | 2 | 5 | 9.02 | 4 | 0.0605 | 0.0067 |

- **Interpretation caution:** with n ~ 200,000 even tiny effects can reach significance, so p-values alone are not the effect size; Cramer's V and mask-distribution distances are the relevant summaries. On raw_v3 these effect sizes are very small and most chi-square tests are non-significant, indicating no strong missingness/label or missingness/pipeline association in this dataset. Missingness rates and patterns are still dataset-specific (see strata/distances); if the official test schema differs, raw missingness could become an identifier or shortcut risk. The missingness-only probes below measure the label and pipeline shortcut available from missingness indicators alone.

### 4.4 Missingness-only shortcut probe vs saved all-object physics models

| setting | target | eval_subset | n | miss_histgb_auc_mean | miss_histgb_auc_sd | miss_histgb_r1_mean | miss_logreg_auc | combined_masked_auc | combined_masked_r1 | complete_only_auc | complete_only_r1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL_MIXED | label | all | 30,003 | 0.5017 | 0.0005 | 0.0077 | 0.5040 | 0.9705 | 0.6168 | 0.9672 | 0.5754 |
| ALL_MIXED | label | complete | 17,859 | 0.5000 | 0.0000 | 0.0000 | 0.5000 | 0.9735 | 0.6510 | 0.9741 | 0.6647 |
| ALL_MIXED | label | incomplete | 12,144 | 0.5040 | 0.0009 | 0.0043 | 0.5070 | 0.9660 | 0.5691 | 0.9579 | 0.5050 |
| ALL_D1_TO_D2 | label | all | 15,001 | 0.5012 | 0.0026 | 0.0106 | 0.4964 | 0.8066 | 0.2178 | 0.7886 | 0.1617 |
| ALL_D1_TO_D2 | label | complete | 8,902 | 0.5000 | 0.0000 | 0.0000 | 0.5000 | 0.8141 | 0.2153 | 0.8038 | 0.2032 |
| ALL_D1_TO_D2 | label | incomplete | 6,099 | 0.5058 | 0.0088 | 0.0031 | 0.4960 | 0.7965 | 0.2172 | 0.7767 | 0.1462 |
| ALL_D2_TO_D1 | label | all | 15,002 | 0.4999 | 0.0013 | 0.0082 | 0.5012 | 0.8407 | 0.1992 | 0.8318 | 0.2174 |
| ALL_D2_TO_D1 | label | complete | 8,957 | 0.5000 | 0.0000 | 0.0000 | 0.5000 | 0.8464 | 0.1995 | 0.8400 | 0.2029 |
| ALL_D2_TO_D1 | label | incomplete | 6,045 | 0.5018 | 0.0033 | 0.0028 | 0.5027 | 0.8315 | 0.1925 | 0.8201 | 0.2364 |
| ALL_MIXED | pipeline | all | 30,003 | 0.5014 | 0.0006 | 0.0061 | 0.5027 | NA | NA | NA | NA |

Validation (source) missingness-only AUC (all objects): `ALL_D1_TO_D2`=0.5021; `ALL_D2_TO_D1`=0.4971; `ALL_MIXED`=0.4995. Full per-seed/per-subset metrics are in `missingness_shortcut_metrics.csv` / `missingness_shortcut_summary.csv`.

- **Comparison boundary:** `combined_masked` saved physics models use full masked physics features plus missingness handling; `complete_only` uses 5-band features only (predictions exist for all objects via masked feature imputation/compatibility; see `reports/lens_physics_v4/incomplete/REPORT.md`). Missingness-only AUC near 0.5 means missingness indicators alone do not explain the all-object physics performance; any clearly elevated value, especially within incomplete objects, is a shortcut risk that must be separated from physics features in the prospective protocol.

### 4.5 Missingness findings (data-driven summary)

- Incomplete-object fractions by stratum: `D1_L=0.401`, `D1_N=0.405`, `D2_L=0.407`, `D2_N=0.406` (max-min = `0.006`).
- Class-vs-missing_any Cramér's V: all=`0.0015`, D1=`0.0039`, D2=`0.0009`; pipeline-vs-band-mask V: `0.0128`; stratum-vs-band-mask V: `0.0115`; D1-vs-D2 mask total variation: `0.0060`.
- Missingness-only label AUC (test, all objects, HistGB mean): ALL_MIXED=`0.5017`, ALL_D1_TO_D2=`0.5012`, ALL_D2_TO_D1=`0.4999`; incomplete-only test AUC: ALL_MIXED=`0.5040`, ALL_D1_TO_D2=`0.5058`, ALL_D2_TO_D1=`0.5018`. Pipeline-identity AUC from missingness (ALL_MIXED test): `0.5014`.

- **Protocol consequence:** on raw_v3, missingness-only indicators are at chance for both label and pipeline, so no missingness shortcut is detected. This is dataset-specific, not a guarantee for the official test set: the frozen January protocol keeps raw missingness out of the primary feature set as a standalone shortcut, includes a missingness-only diagnostic control, and evaluates thresholds separately for complete vs incomplete subsets.

## 5. Limitations, provenance, and reproduce

- **Trust boundary:** post-hoc exploratory analysis of already-observed target splits; seed-42 error exact counts and examples are single-seed descriptions (five-seed main results are in `reports/lens_physics_v4`). Rescued/lost comparisons use each model's own source-val 1%-FPR threshold, not a shared threshold.
- **v4 result provenance caveat:** v4 ablation tables reuse saved predictions and have no paired ablation error bars; v4 feature design and verifier were informed by earlier v3 retrieval failures/target-test observations, so none of these diagnostics constitute prospective validation.
- **Shift caveats:** feature shifts use target-test labels for label-conditional summaries; robust IQR standardization can be unstable for near-constant/sparse features (scale fallback recorded in CSV); descriptive correlations across seven groups are underpowered.
- **Missingness caveats:** association tests are large-N descriptive; missingness-only probes are diagnostic new fits on frozen splits (not candidate models for the paper's main claim); if the official test set's missingness/schema differs, all missingness behavior must be re-audited without target tuning.
- **UNVERIFIED items:** official test schema/metrics/prevalence/license unavailable as of 2026-12-26; absence of undocumented exploratory peeking and clean-clone full reproduction remain UNVERIFIED.

### Reproduce

```powershell
$env:PYTHONPATH='src;.;scripts'; .venv\Scripts\python.exe scripts\diagnose_transfer_error_missingness.py
```

The script is read-only for input data/splits/saved predictions and writes only the listed output directory. Missingness-only probes are seeded (runtime in JSON).
