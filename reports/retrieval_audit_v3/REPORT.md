# Candidate-Retrieval Audit and Failure Taxonomy (`raw_v3`)

**Generated:** 2026-12-24 (script runtime 373.0s)
**Script:** [`scripts/retrieval_failure_audit_v3.py`](../../../scripts/retrieval_failure_audit_v3.py)
**Tests:** [`tests/test_retrieval_audit_v3.py`](../../../tests/test_retrieval_audit_v3.py)
**Inputs:** saved hold-out test predictions (already existing, nothing retrained) and `data/processed_v3/lens_features_v3.parquet`.

**Scope caveat:** all feature models are seed-42 HistGradientBoosting models and the CNN member is the 3-seed dihedral-TTA ensemble (seeds 42/101/202), aligned on the identical frozen complete-object test splits. Bins are an exploratory, post-hoc description of saved errors; they are not a pre-registered analysis.

## 1. Main retrieval table

Balanced ROC-AUC hides what happens at candidate-inspection budgets. `R@FPR` is recall at a fixed false-positive rate; `P@top1%` / `R@top1%` flag exactly the top 1% of scores (label-free quantile selector); `cand/lens` is candidates per recovered lens. Full 0.1% / 1% / 5% budget metrics are in `retrieval_summary.csv`.

| Setting | Model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top1% | R@top1% | cand/lens |
|---|---|---|---|---|---|---|---|---|
| MIXED | e1_histgb | 0.9558 | 0.9559 | 0.2653 | 0.5416 | 1.0000 | 0.0200 | 1.00 |
| MIXED | lens115_histgb | 0.9806 | 0.9813 | 0.5052 | 0.7352 | 1.0000 | 0.0200 | 1.00 |
| MIXED | physics_core_histgb | 0.9794 | 0.9800 | 0.4857 | 0.7196 | 1.0000 | 0.0200 | 1.00 |
| MIXED | cnn4_seed42 | 0.9864 | 0.9864 | 0.5219 | 0.7669 | 1.0000 | 0.0200 | 1.00 |
| MIXED | cnn_tta_3seed | 0.9907 | 0.9906 | 0.5343 | 0.8264 | 1.0000 | 0.0200 | 1.00 |
| MIXED | fusion_fixed_0p5 | 0.9910 | 0.9910 | 0.6195 | 0.8270 | 1.0000 | 0.0200 | 1.00 |
| MIXED | fusion_agreement | 0.9918 | 0.9918 | 0.5924 | 0.8423 | 1.0000 | 0.0200 | 1.00 |
| D1_TO_D2 | e1_histgb | 0.6384 | 0.6551 | 0.0277 | 0.0796 | 0.9775 | 0.0196 | 1.02 |
| D1_TO_D2 | lens115_histgb | 0.7446 | 0.7478 | 0.0315 | 0.1178 | 0.9663 | 0.0193 | 1.03 |
| D1_TO_D2 | physics_core_histgb | 0.7627 | 0.7657 | 0.0490 | 0.1407 | 1.0000 | 0.0200 | 1.00 |
| D1_TO_D2 | cnn4_seed42 | 0.7103 | 0.7248 | 0.0000 | 0.1320 | 0.8202 | 0.0164 | 1.22 |
| D1_TO_D2 | cnn_tta_3seed | 0.6844 | 0.6958 | 0.0162 | 0.0906 | 0.9438 | 0.0189 | 1.06 |
| D1_TO_D2 | fusion_fixed_0p5 | 0.7438 | 0.7626 | 0.0715 | 0.1547 | 1.0000 | 0.0200 | 1.00 |
| D1_TO_D2 | fusion_agreement | 0.7347 | 0.7524 | 0.0769 | 0.1524 | 1.0000 | 0.0200 | 1.00 |
| D2_TO_D1 | e1_histgb | 0.6550 | 0.6677 | 0.0245 | 0.0585 | 0.9778 | 0.0196 | 1.02 |
| D2_TO_D1 | lens115_histgb | 0.8946 | 0.9046 | 0.1623 | 0.3456 | 1.0000 | 0.0200 | 1.00 |
| D2_TO_D1 | physics_core_histgb | 0.8782 | 0.8891 | 0.1271 | 0.3156 | 1.0000 | 0.0200 | 1.00 |
| D2_TO_D1 | cnn4_seed42 | 0.5925 | 0.5958 | 0.0122 | 0.0418 | 0.8889 | 0.0178 | 1.12 |
| D2_TO_D1 | cnn_tta_3seed | 0.5691 | 0.5884 | 0.0154 | 0.0403 | 0.9000 | 0.0180 | 1.11 |
| D2_TO_D1 | fusion_fixed_0p5 | 0.7949 | 0.7881 | 0.0559 | 0.1402 | 1.0000 | 0.0200 | 1.00 |
| D2_TO_D1 | fusion_agreement | 0.8085 | 0.7928 | 0.0343 | 0.1030 | 0.9778 | 0.0196 | 1.02 |

## 2. Paired retrieval deltas (1000 stratified bootstrap resamples)

| Setting | Candidate - reference | Metric | Delta | 95% CI | frac > 0 |
|---|---|---|---|---|---|
| MIXED | lens115_histgb - e1_histgb | roc_auc | 0.0248 | [0.0227, 0.0267] | 1.000 |
| MIXED | lens115_histgb - e1_histgb | recall_at_fpr_0p1pct | 0.2399 | [0.1765, 0.3063] | 1.000 |
| MIXED | lens115_histgb - e1_histgb | recall_at_fpr_1pct | 0.1936 | [0.1612, 0.2144] | 1.000 |
| MIXED | lens115_histgb - e1_histgb | precision_at_top_1pct | 0.0000 | [0.0000, 0.0000] | 0.000 |
| MIXED | lens115_histgb - cnn_tta_3seed | roc_auc | -0.0101 | [-0.0113, -0.0089] | 0.000 |
| MIXED | lens115_histgb - cnn_tta_3seed | recall_at_fpr_0p1pct | -0.0291 | [-0.1478, 0.0295] | 0.129 |
| MIXED | lens115_histgb - cnn_tta_3seed | recall_at_fpr_1pct | -0.0913 | [-0.1207, -0.0643] | 0.000 |
| MIXED | lens115_histgb - cnn_tta_3seed | precision_at_top_1pct | 0.0000 | [0.0000, 0.0000] | 0.000 |
| D1_TO_D2 | lens115_histgb - e1_histgb | roc_auc | 0.1061 | [0.0957, 0.1160] | 1.000 |
| D1_TO_D2 | lens115_histgb - e1_histgb | recall_at_fpr_0p1pct | 0.0038 | [-0.0160, 0.0349] | 0.655 |
| D1_TO_D2 | lens115_histgb - e1_histgb | recall_at_fpr_1pct | 0.0382 | [0.0169, 0.0585] | 1.000 |
| D1_TO_D2 | lens115_histgb - e1_histgb | precision_at_top_1pct | -0.0112 | [-0.0562, 0.0449] | 0.331 |
| D1_TO_D2 | lens115_histgb - cnn_tta_3seed | roc_auc | 0.0601 | [0.0493, 0.0713] | 1.000 |
| D1_TO_D2 | lens115_histgb - cnn_tta_3seed | recall_at_fpr_0p1pct | 0.0153 | [-0.0047, 0.0445] | 0.908 |
| D1_TO_D2 | lens115_histgb - cnn_tta_3seed | recall_at_fpr_1pct | 0.0272 | [-0.0032, 0.0558] | 0.958 |
| D1_TO_D2 | lens115_histgb - cnn_tta_3seed | precision_at_top_1pct | 0.0225 | [-0.0225, 0.1011] | 0.848 |
| D2_TO_D1 | lens115_histgb - e1_histgb | roc_auc | 0.2396 | [0.2288, 0.2500] | 1.000 |
| D2_TO_D1 | lens115_histgb - e1_histgb | recall_at_fpr_0p1pct | 0.1378 | [0.0708, 0.1879] | 1.000 |
| D2_TO_D1 | lens115_histgb - e1_histgb | recall_at_fpr_1pct | 0.2871 | [0.2426, 0.3290] | 1.000 |
| D2_TO_D1 | lens115_histgb - e1_histgb | precision_at_top_1pct | 0.0222 | [0.0000, 0.0667] | 0.908 |
| D2_TO_D1 | lens115_histgb - cnn_tta_3seed | roc_auc | 0.3256 | [0.3135, 0.3385] | 1.000 |
| D2_TO_D1 | lens115_histgb - cnn_tta_3seed | recall_at_fpr_0p1pct | 0.1469 | [0.0817, 0.1950] | 1.000 |
| D2_TO_D1 | lens115_histgb - cnn_tta_3seed | recall_at_fpr_1pct | 0.3054 | [0.2579, 0.3463] | 1.000 |
| D2_TO_D1 | lens115_histgb - cnn_tta_3seed | precision_at_top_1pct | 0.1000 | [0.0333, 0.1778] | 1.000 |

## 3. Source-threshold transfer

The saved validation-F1 threshold is applied unchanged to the held-out target test split. The threshold does not transfer; mis-calibrated FPR is the dominant failure.

| Setting | Model | Threshold | Recall | FPR | Precision (balanced) | Flag rate |
|---|---|---|---|---|---|---|
| MIXED | e1_histgb | 0.4716 | 0.9027 | 0.1378 | 0.8678 | 0.5207 |
| MIXED | lens115_histgb | 0.5239 | 0.9277 | 0.0758 | 0.9246 | 0.5023 |
| MIXED | physics_core_histgb | 0.5238 | 0.9234 | 0.0782 | 0.9221 | 0.5013 |
| MIXED | cnn4_seed42 | NA | 0.9581 | 0.0869 | 0.9170 | 0.5230 |
| D1_TO_D2 | e1_histgb | 0.5124 | 0.6727 | 0.4987 | 0.5739 | 0.5856 |
| D1_TO_D2 | lens115_histgb | 0.5341 | 0.8051 | 0.4749 | 0.6287 | 0.6399 |
| D1_TO_D2 | physics_core_histgb | 0.5073 | 0.8541 | 0.5211 | 0.6208 | 0.6875 |
| D1_TO_D2 | cnn4_seed42 | NA | 0.5755 | 0.2512 | 0.6958 | 0.4133 |
| D2_TO_D1 | e1_histgb | 0.4126 | 0.6072 | 0.3871 | 0.6122 | 0.4975 |
| D2_TO_D1 | lens115_histgb | 0.4685 | 0.8609 | 0.2339 | 0.7875 | 0.5484 |
| D2_TO_D1 | physics_core_histgb | 0.4971 | 0.8037 | 0.1978 | 0.8035 | 0.5017 |
| D2_TO_D1 | cnn4_seed42 | NA | 0.4732 | 0.3656 | 0.5657 | 0.4196 |

## 4. Failure taxonomy by physics descriptors

Held-out AUC and recall@1%FPR inside bins of saved lens features. `binned` descriptors use fixed physical-style edges; `no pair` collects objects with fewer than two detected peaks. The full bin table is `failure_taxonomy_by_bin.csv`.

### 4.1 Peak-count bins (lens_115 vs 3-seed TTA CNN)

| Setting | Model | Bin | n | n lenses | AUC | R@1%FPR | P@top1% |
|---|---|---|---|---|---|---|---|
| MIXED | lens115_histgb | 1 peak | 6912 | 2358 | 0.9846 | 0.7841 | 1.0000 |
| MIXED | lens115_histgb | 2 peaks | 6683 | 3637 | 0.9718 | 0.6538 | 1.0000 |
| MIXED | lens115_histgb | 3+ peaks | 3789 | 2929 | 0.9707 | 0.6466 | 1.0000 |
| MIXED | lens115_histgb | 0 peaks | 475 | 17 | 0.9459 | 0.2941 | 0.8000 |
| MIXED | cnn_tta_3seed | 1 peak | 6912 | 2358 | 0.9926 | 0.8562 | 1.0000 |
| MIXED | cnn_tta_3seed | 2 peaks | 6683 | 3637 | 0.9853 | 0.7646 | 1.0000 |
| MIXED | cnn_tta_3seed | 3+ peaks | 3789 | 2929 | 0.9900 | 0.8249 | 1.0000 |
| MIXED | cnn_tta_3seed | 0 peaks | 475 | 17 | 0.9568 | 0.5294 | 1.0000 |
| D1_TO_D2 | lens115_histgb | 1 peak | 2213 | 477 | 0.7422 | 0.2453 | 1.0000 |
| D1_TO_D2 | lens115_histgb | 2 peaks | 3665 | 1768 | 0.6842 | 0.0645 | 0.9189 |
| D1_TO_D2 | lens115_histgb | 3+ peaks | 2928 | 2188 | 0.7169 | 0.1124 | 1.0000 |
| D1_TO_D2 | lens115_histgb | 0 peaks | 96 | 15 | 0.5868 | 0.0000 | NA |
| D1_TO_D2 | cnn_tta_3seed | 1 peak | 2213 | 477 | 0.7196 | 0.0860 | 0.6818 |
| D1_TO_D2 | cnn_tta_3seed | 2 peaks | 3665 | 1768 | 0.6643 | 0.0594 | 0.8919 |
| D1_TO_D2 | cnn_tta_3seed | 3+ peaks | 2928 | 2188 | 0.6934 | 0.1275 | 1.0000 |
| D1_TO_D2 | cnn_tta_3seed | 0 peaks | 96 | 15 | 0.5045 | 0.0667 | NA |
| D2_TO_D1 | lens115_histgb | 1 peak | 4699 | 1881 | 0.9269 | 0.5789 | 1.0000 |
| D2_TO_D1 | lens115_histgb | 2 peaks | 3018 | 1869 | 0.7814 | 0.2162 | 1.0000 |
| D2_TO_D1 | lens115_histgb | 3+ peaks | 861 | 741 | 0.9009 | 0.5870 | 1.0000 |
| D2_TO_D1 | lens115_histgb | 0 peaks | 379 | 2 | NA | NA | 0.0000 |
| D2_TO_D1 | cnn_tta_3seed | 1 peak | 4699 | 1881 | 0.5300 | 0.0532 | 0.9149 |
| D2_TO_D1 | cnn_tta_3seed | 2 peaks | 3018 | 1869 | 0.4718 | 0.0198 | 0.8667 |
| D2_TO_D1 | cnn_tta_3seed | 3+ peaks | 861 | 741 | 0.4738 | 0.0486 | 1.0000 |
| D2_TO_D1 | cnn_tta_3seed | 0 peaks | 379 | 2 | NA | NA | 0.2500 |

### 4.2 Hardest descriptor bins (lowest AUC, at least 40 lenses)

**lens115_histgb**

| Setting | Descriptor | Bin | n lenses | AUC | R@1%FPR |
|---|---|---|---|---|---|
| MIXED | g_peak_snr | Q1 | 1653 | 0.9459 | 0.4815 |
| MIXED | i_background | Q1 | 1915 | 0.9531 | 0.5379 |
| MIXED | peak_pair_logratio_std | 0.5-0.8 | 1179 | 0.9535 | 0.4885 |
| MIXED | i_asymmetry | Q1 | 2983 | 0.9592 | 0.6152 |
| MIXED | peak_pair_distance | <4 px | 98 | 0.9617 | 0.7449 |
| MIXED | peak_pair_logratio_mean_abs | 0.5-1.0 | 2173 | 0.9654 | 0.6507 |
| D1_TO_D2 | peak_pair_logratio_std | 0.5-0.8 | 749 | 0.6247 | 0.0467 |
| D1_TO_D2 | peak_pair_logratio_mean_abs | 0.2-0.5 | 1135 | 0.6460 | 0.0493 |
| D1_TO_D2 | peak_pair_logratio_std | 0.2-0.5 | 1180 | 0.6546 | 0.0314 |
| D1_TO_D2 | peak_pair_sed_corr | >=0.8 | 3661 | 0.6618 | 0.0901 |
| D1_TO_D2 | peak2_to_peak1_snr | <0.25 | 283 | 0.6637 | 0.1095 |
| D1_TO_D2 | peak2_to_peak1_snr | 0.5-0.75 | 1152 | 0.6710 | 0.0868 |
| D2_TO_D1 | peak_pair_sed_corr | 0.0-0.5 | 66 | 0.4315 | 0.0000 |
| D2_TO_D1 | peak_pair_sed_corr | 0.5-0.8 | 274 | 0.5869 | 0.0292 |
| D2_TO_D1 | peak_pair_logratio_std | 0.5-0.8 | 430 | 0.6666 | 0.1512 |
| D2_TO_D1 | peak_pair_logratio_std | >=0.8 | 59 | 0.6685 | 0.0847 |
| D2_TO_D1 | peak_pair_distance | 7-10 px | 948 | 0.7195 | 0.2532 |
| D2_TO_D1 | i_half_light_radius | Q4 | 416 | 0.7262 | 0.1875 |

**cnn_tta_3seed**

| Setting | Descriptor | Bin | n lenses | AUC | R@1%FPR |
|---|---|---|---|---|---|
| MIXED | g_peak_snr | Q1 | 1653 | 0.9781 | 0.6770 |
| MIXED | i_asymmetry | Q1 | 2983 | 0.9784 | 0.7147 |
| MIXED | i_background | Q1 | 1915 | 0.9805 | 0.7060 |
| MIXED | peak_pair_logratio_std | 0.5-0.8 | 1179 | 0.9815 | 0.6667 |
| MIXED | peak2_to_peak1_snr | 0.25-0.5 | 1548 | 0.9827 | 0.7003 |
| MIXED | peak_pair_logratio_mean_abs | >=1.0 | 1429 | 0.9832 | 0.7341 |
| D1_TO_D2 | peak_pair_sed_corr | 0.5-0.8 | 260 | 0.5648 | 0.0385 |
| D1_TO_D2 | peak_pair_logratio_std | >=0.8 | 184 | 0.5996 | 0.0326 |
| D1_TO_D2 | i_ellipticity | Q4 | 1057 | 0.6013 | 0.0331 |
| D1_TO_D2 | i_asymmetry | Q1 | 1302 | 0.6068 | 0.0960 |
| D1_TO_D2 | peak_pair_logratio_std | 0.5-0.8 | 749 | 0.6220 | 0.0254 |
| D1_TO_D2 | i_half_light_radius | Q1 | 1336 | 0.6309 | 0.0741 |
| D2_TO_D1 | peak_pair_logratio_mean_abs | <0.2 | 352 | 0.3430 | NA |
| D2_TO_D1 | peak_pair_logratio_std | <0.2 | 1225 | 0.3970 | 0.0359 |
| D2_TO_D1 | peak_pair_sed_corr | 0.5-0.8 | 274 | 0.4144 | 0.0073 |
| D2_TO_D1 | g_peak_snr | Q4 | 1333 | 0.4174 | 0.0015 |
| D2_TO_D1 | peak2_to_peak1_snr | 0.25-0.5 | 661 | 0.4213 | 0.0242 |
| D2_TO_D1 | peak_pair_sed_corr | 0.0-0.5 | 66 | 0.4235 | 0.0000 |

### 4.3 Error-group descriptor medians (lens_115 at source threshold)

Median feature value for true positives (TP), false negatives (FN), false positives (FP), and true negatives (TN) on the shifted test splits (`error_group_summary.csv` has IQRs).

| Setting | Feature | TP | FN | FP | TN |
|---|---|---|---|---|---|
| D1_TO_D2 | peak_count | 3.000 | 2.000 | 2.000 | 1.000 |
| D1_TO_D2 | peak2_to_peak1_snr | 0.665 | 0.473 | 0.470 | 0.000 |
| D1_TO_D2 | peak_pair_distance | 8.246 | 9.899 | 7.280 | 0.000 |
| D1_TO_D2 | peak_pair_sed_corr | 0.974 | 0.890 | 0.926 | 0.000 |
| D1_TO_D2 | peak_pair_logratio_std | 0.168 | 0.251 | 0.278 | 0.000 |
| D1_TO_D2 | peak_pair_logratio_mean_abs | 0.429 | 0.687 | 0.408 | 0.000 |
| D1_TO_D2 | g_peak_snr | 15.106 | 15.661 | 13.245 | 16.576 |
| D1_TO_D2 | i_background | -0.013 | -0.010 | -0.016 | -0.014 |
| D1_TO_D2 | i_noise | 0.132 | 0.133 | 0.135 | 0.133 |
| D1_TO_D2 | i_asymmetry | 0.342 | 0.379 | 0.382 | 0.457 |
| D1_TO_D2 | i_half_light_radius | 6.083 | 6.083 | 6.403 | 6.403 |
| D1_TO_D2 | i_sector_max_frac | 0.231 | 0.243 | 0.269 | 0.278 |
| D1_TO_D2 | i_ellipticity | 0.209 | 0.258 | 0.249 | 0.240 |
| D2_TO_D1 | peak_count | 2.000 | 2.000 | 2.000 | 1.000 |
| D2_TO_D1 | peak2_to_peak1_snr | 0.244 | 0.117 | 0.104 | 0.000 |
| D2_TO_D1 | peak_pair_distance | 5.099 | 6.325 | 7.000 | 0.000 |
| D2_TO_D1 | peak_pair_sed_corr | 0.877 | 0.404 | 0.399 | 0.000 |
| D2_TO_D1 | peak_pair_logratio_std | 0.026 | 0.237 | 0.127 | 0.000 |
| D2_TO_D1 | peak_pair_logratio_mean_abs | 0.196 | 0.448 | 0.353 | 0.000 |
| D2_TO_D1 | g_peak_snr | 66.843 | 48.549 | 25.475 | 32.603 |
| D2_TO_D1 | i_background | 0.020 | 0.013 | 0.005 | -0.001 |
| D2_TO_D1 | i_noise | 0.135 | 0.135 | 0.134 | 0.131 |
| D2_TO_D1 | i_asymmetry | 0.346 | 0.552 | 0.598 | 0.607 |
| D2_TO_D1 | i_half_light_radius | 4.472 | 6.325 | 5.831 | 6.000 |
| D2_TO_D1 | i_sector_max_frac | 0.251 | 0.424 | 0.298 | 0.277 |
| D2_TO_D1 | i_ellipticity | 0.152 | 0.295 | 0.210 | 0.104 |

## 5. Contact sheets

Each sheet shows the six highest-scoring false positives (top row, RGB=i/r/g robust SNR composite) and the six lowest-scoring false negatives (bottom row) for `lens115_histgb`.

![Contact sheet MIXED](contact_sheet_MIXED.png)

![Contact sheet D1_TO_D2](contact_sheet_D1_TO_D2.png)

![Contact sheet D2_TO_D1](contact_sheet_D2_TO_D1.png)

## 6. What this audit implies

- Judge new features/models on recall at 0.1%/1% FPR and precision at fixed top-k budgets, not only balanced ROC-AUC.
- Compare the peak-count and pair-SED bins to see whether misses are single-peak objects (detector/extractor limitation) or multi-peak objects with weak/achromatic evidence (classifier limitation).
- These bins use saved seed-42 predictions; multi-seed and masked-band versions remain future work.
