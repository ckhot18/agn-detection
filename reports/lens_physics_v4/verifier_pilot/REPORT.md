# Calibration-Free Physical Lens-Model Verifier Pilot

**Generated:** 2026-12-25 (provenance commit `9487a38b2971af65fb5fc77d31f2bf7321776951`)

**Scope:** small-scope physical verifier with 13 deterministic features (SIS lens-equation consistency of multi-band peaks, pair opposition / ring-radius geometry, elliptical galaxy-model subtraction and annular arc residuals). Evaluated standalone, appended to v4 feature tables, and rank-fused with v4 baselines on frozen `raw_v3` complete-object splits with five HistGB seeds (42/101/202/303/404). All target-test comparisons are exploratory/post-hoc; verifier thresholds and feature definitions were informed by the earlier v3 retrieval audit and a small prototype. Source validation only chooses appended/fusion weights. Bootstrap deltas use `n_boot=1000`, seed 42, strata `pipeline_code_class_code`.

**Verifier features:** `lmv_n_peaks`, `lmv_sis2_rms_norm`, `lmv_sis3_rms_norm`, `lmv_sis4_rms_norm`, `lmv_sis4_theta_e`, `lmv_sis_evidence`, `lmv_ring_radius_cv`, `lmv_pair_opposition`, `lmv_ell_arc_flux_frac`, `lmv_ell_arc_peak_snr`, `lmv_ell_arc_az_cv`, `lmv_ell_arc_coverage`, `lmv_ell_arc_corr_mean`. Peak-poor objects have NaN in `lmv_ring_radius_cv`, `lmv_sis2_rms_norm`, `lmv_sis3_rms_norm`, `lmv_sis4_rms_norm`, `lmv_sis4_theta_e`; other verifier fields are finite. Measurements are invariant to per-band flux scaling and additive background offsets.

## 1. Held-out test retrieval (5-seed mean ± SD)

| Setting | Feature set | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top0.1% | P@top1% |
|---|---|---|---|---|---|---|---|---|
| MIXED | lens_115 | 115 | 0.9807 ± 0.0002 | 0.9813 | 0.5047 | 0.7304 | 1.0000 | 1.0000 |
| MIXED | lens_v4_83 | 83 | 0.9741 ± 0.0001 | 0.9747 | 0.3657 | 0.6647 | 1.0000 | 1.0000 |
| MIXED | lens_v4_physics_core | 67 | 0.9726 ± 0.0002 | 0.9733 | 0.3819 | 0.6554 | 1.0000 | 1.0000 |
| MIXED | verifier_13 | 13 | 0.9293 ± 0.0003 | 0.9327 | 0.2223 | 0.4469 | 1.0000 | 1.0000 |
| MIXED | lens_v4_83_plus_verifier | 96 | 0.9761 ± 0.0001 | 0.9767 | 0.3913 | 0.6812 | 1.0000 | 1.0000 |
| MIXED | lens_v4_physics_core_plus_verifier | 80 | 0.9745 ± 0.0001 | 0.9753 | 0.4065 | 0.6780 | 1.0000 | 1.0000 |
| D1_TO_D2 | lens_115 | 115 | 0.7420 ± 0.0060 | 0.7469 | 0.0361 | 0.1210 | 1.0000 | 0.9753 |
| D1_TO_D2 | lens_v4_83 | 83 | 0.8038 ± 0.0014 | 0.8181 | 0.1094 | 0.2032 | 1.0000 | 1.0000 |
| D1_TO_D2 | lens_v4_physics_core | 67 | 0.8064 ± 0.0046 | 0.8217 | 0.1026 | 0.2076 | 1.0000 | 1.0000 |
| D1_TO_D2 | verifier_13 | 13 | 0.7402 ± 0.0022 | 0.7685 | 0.1258 | 0.1953 | 1.0000 | 1.0000 |
| D1_TO_D2 | lens_v4_83_plus_verifier | 96 | 0.8014 ± 0.0022 | 0.8187 | 0.0960 | 0.2181 | 1.0000 | 1.0000 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | 80 | 0.8028 ± 0.0016 | 0.8220 | 0.1009 | 0.2215 | 1.0000 | 1.0000 |
| D2_TO_D1 | lens_115 | 115 | 0.8965 ± 0.0017 | 0.9057 | 0.1470 | 0.3468 | 1.0000 | 1.0000 |
| D2_TO_D1 | lens_v4_83 | 83 | 0.8400 ± 0.0024 | 0.8476 | 0.1029 | 0.2029 | 1.0000 | 1.0000 |
| D2_TO_D1 | lens_v4_physics_core | 67 | 0.8337 ± 0.0025 | 0.8416 | 0.1026 | 0.2006 | 1.0000 | 1.0000 |
| D2_TO_D1 | verifier_13 | 13 | 0.7798 ± 0.0039 | 0.7857 | 0.0579 | 0.1469 | 1.0000 | 1.0000 |
| D2_TO_D1 | lens_v4_83_plus_verifier | 96 | 0.8518 ± 0.0018 | 0.8666 | 0.1190 | 0.2629 | 1.0000 | 1.0000 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | 80 | 0.8444 ± 0.0028 | 0.8583 | 0.1122 | 0.2412 | 1.0000 | 1.0000 |

## 2. Paired seed deltas (candidate - reference)

| Setting | Candidate | Reference | Metric | Mean Δ | SD | Min | Max | frac > 0 |
|---|---|---|---|---|---|---|---|---|
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_average_precision | +0.0007 | 0.0015 | -0.0009 | +0.0023 | 0.60 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_0p1pct | -0.0135 | 0.0191 | -0.0299 | +0.0182 | 0.20 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_1pct | +0.0149 | 0.0051 | +0.0092 | +0.0202 | 1.00 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | lens_v4_83_plus_verifier | lens_v4_83 | test_roc_auc | -0.0025 | 0.0015 | -0.0042 | -0.0002 | 0.00 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_average_precision | +0.0003 | 0.0038 | -0.0025 | +0.0066 | 0.40 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_0p1pct | -0.0017 | 0.0046 | -0.0081 | +0.0038 | 0.40 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_1pct | +0.0139 | 0.0095 | +0.0022 | +0.0245 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_roc_auc | -0.0036 | 0.0034 | -0.0072 | +0.0012 | 0.20 |
| D1_TO_D2 | verifier_13 | lens_115 | test_average_precision | +0.0216 | 0.0079 | +0.0161 | +0.0355 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_115 | test_precision_at_top_1pct | +0.0247 | 0.0146 | +0.0112 | +0.0449 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_115 | test_recall_at_fpr_0p1pct | +0.0897 | 0.0073 | +0.0771 | +0.0960 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_115 | test_recall_at_fpr_1pct | +0.0742 | 0.0065 | +0.0643 | +0.0812 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_115 | test_recall_at_top_1pct | +0.0005 | 0.0003 | +0.0002 | +0.0009 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_115 | test_roc_auc | -0.0018 | 0.0075 | -0.0063 | +0.0116 | 0.20 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_average_precision | -0.0495 | 0.0024 | -0.0523 | -0.0462 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_recall_at_fpr_0p1pct | +0.0164 | 0.0129 | -0.0061 | +0.0261 | 0.80 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_recall_at_fpr_1pct | -0.0079 | 0.0011 | -0.0092 | -0.0067 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_83 | test_roc_auc | -0.0636 | 0.0029 | -0.0664 | -0.0592 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_average_precision | -0.0532 | 0.0055 | -0.0595 | -0.0468 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_0p1pct | +0.0232 | 0.0154 | +0.0106 | +0.0492 | 1.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_1pct | -0.0123 | 0.0046 | -0.0180 | -0.0081 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D1_TO_D2 | verifier_13 | lens_v4_physics_core | test_roc_auc | -0.0662 | 0.0062 | -0.0729 | -0.0596 | 0.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_average_precision | +0.0191 | 0.0035 | +0.0140 | +0.0233 | 1.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_0p1pct | +0.0161 | 0.0093 | +0.0091 | +0.0320 | 1.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_1pct | +0.0600 | 0.0166 | +0.0438 | +0.0852 | 1.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_83_plus_verifier | lens_v4_83 | test_roc_auc | +0.0118 | 0.0033 | +0.0078 | +0.0158 | 1.00 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_average_precision | +0.0167 | 0.0042 | +0.0120 | +0.0227 | 1.00 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_0p1pct | +0.0096 | 0.0103 | -0.0016 | +0.0252 | 0.80 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_1pct | +0.0406 | 0.0158 | +0.0176 | +0.0608 | 1.00 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_roc_auc | +0.0107 | 0.0033 | +0.0073 | +0.0151 | 1.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_average_precision | -0.1201 | 0.0062 | -0.1277 | -0.1127 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_recall_at_fpr_0p1pct | -0.0891 | 0.0215 | -0.1175 | -0.0694 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_recall_at_fpr_1pct | -0.2000 | 0.0142 | -0.2132 | -0.1787 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_115 | test_roc_auc | -0.1167 | 0.0056 | -0.1247 | -0.1103 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_average_precision | -0.0619 | 0.0049 | -0.0692 | -0.0574 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_recall_at_fpr_0p1pct | -0.0450 | 0.0097 | -0.0572 | -0.0341 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_recall_at_fpr_1pct | -0.0560 | 0.0098 | -0.0717 | -0.0481 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_83 | test_roc_auc | -0.0603 | 0.0039 | -0.0658 | -0.0572 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_average_precision | -0.0559 | 0.0041 | -0.0624 | -0.0516 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_0p1pct | -0.0447 | 0.0110 | -0.0619 | -0.0318 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_1pct | -0.0538 | 0.0065 | -0.0625 | -0.0470 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | verifier_13 | lens_v4_physics_core | test_roc_auc | -0.0539 | 0.0021 | -0.0573 | -0.0515 | 0.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_average_precision | +0.0020 | 0.0001 | +0.0019 | +0.0021 | 1.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_0p1pct | +0.0256 | 0.0118 | +0.0083 | +0.0358 | 1.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_fpr_1pct | +0.0166 | 0.0088 | +0.0027 | +0.0247 | 1.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_83_plus_verifier | lens_v4_83 | test_roc_auc | +0.0020 | 0.0002 | +0.0018 | +0.0022 | 1.00 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_average_precision | +0.0020 | 0.0003 | +0.0015 | +0.0022 | 1.00 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_0p1pct | +0.0246 | 0.0196 | -0.0063 | +0.0443 | 0.80 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_fpr_1pct | +0.0227 | 0.0036 | +0.0191 | +0.0274 | 1.00 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_physics_core_plus_verifier | lens_v4_physics_core | test_roc_auc | +0.0019 | 0.0003 | +0.0015 | +0.0021 | 1.00 |
| MIXED | verifier_13 | lens_115 | test_average_precision | -0.0487 | 0.0004 | -0.0492 | -0.0481 | 0.00 |
| MIXED | verifier_13 | lens_115 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_115 | test_recall_at_fpr_0p1pct | -0.2824 | 0.0099 | -0.2982 | -0.2742 | 0.00 |
| MIXED | verifier_13 | lens_115 | test_recall_at_fpr_1pct | -0.2835 | 0.0068 | -0.2956 | -0.2799 | 0.00 |
| MIXED | verifier_13 | lens_115 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_115 | test_roc_auc | -0.0514 | 0.0004 | -0.0517 | -0.0508 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_average_precision | -0.0420 | 0.0003 | -0.0425 | -0.0418 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_recall_at_fpr_0p1pct | -0.1433 | 0.0148 | -0.1571 | -0.1273 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_recall_at_fpr_1pct | -0.2178 | 0.0047 | -0.2229 | -0.2106 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_v4_83 | test_roc_auc | -0.0449 | 0.0002 | -0.0452 | -0.0446 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_average_precision | -0.0406 | 0.0004 | -0.0410 | -0.0402 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_0p1pct | -0.1595 | 0.0158 | -0.1845 | -0.1479 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_recall_at_fpr_1pct | -0.2085 | 0.0070 | -0.2150 | -0.1987 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | verifier_13 | lens_v4_physics_core | test_roc_auc | -0.0433 | 0.0003 | -0.0438 | -0.0429 | 0.00 |

## 3. Seed-42 paired stratified bootstrap deltas

| Setting | Comparison | Score kind | Metric | Δ | 95% CI | frac > 0 |
|---|---|---|---|---|---|---|
| MIXED | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | -0.0107 | [-0.0119, -0.0096] | 0.000 |
| MIXED | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0254 | [-0.0762, +0.0690] | 0.298 |
| MIXED | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | -0.0529 | [-0.0730, -0.0287] | 0.000 |
| MIXED | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0448 | [+0.0421, +0.0475] | 1.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.1669 | [+0.0478, +0.2221] | 1.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.2267 | [+0.1925, +0.2534] | 1.000 |
| MIXED | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | -0.0102 | [-0.0114, -0.0091] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0419 | [-0.0762, +0.0574] | 0.157 |
| MIXED | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | -0.0504 | [-0.0785, -0.0209] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0433 | [+0.0406, +0.0459] | 1.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.1774 | [+0.0603, +0.2095] | 1.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.2227 | [+0.1810, +0.2473] | 1.000 |
| MIXED | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | verifier_13_minus_lens_115 | seed_42_model | roc_auc | -0.0514 | [-0.0543, -0.0486] | 0.000 |
| MIXED | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_0p1pct | -0.2742 | [-0.3301, -0.2222] | 0.000 |
| MIXED | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_1pct | -0.2811 | [-0.3182, -0.2492] | 0.000 |
| MIXED | verifier_13_minus_lens_115 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_83 | seed_42_model | roc_auc | -0.0449 | [-0.0477, -0.0423] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | -0.1277 | [-0.2172, -0.0417] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | -0.2165 | [-0.2528, -0.1871] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_physics_core | seed_42_model | roc_auc | -0.0432 | [-0.0460, -0.0406] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | -0.1479 | [-0.2123, -0.0695] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | -0.1987 | [-0.2374, -0.1704] | 0.000 |
| MIXED | verifier_13_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | roc_auc | +0.0018 | [+0.0013, +0.0024] | 1.000 |
| MIXED | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | +0.0185 | [-0.0514, +0.0849] | 0.746 |
| MIXED | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | +0.0027 | [-0.0143, +0.0263] | 0.664 |
| MIXED | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | roc_auc | +0.0021 | [+0.0015, +0.0026] | 1.000 |
| MIXED | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | +0.0379 | [-0.0141, +0.0941] | 0.896 |
| MIXED | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | +0.0208 | [-0.0031, +0.0426] | 0.958 |
| MIXED | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | -0.0071 | [-0.0115, -0.0027] | 0.004 |
| D1_TO_D2 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0065 | [-0.0135, +0.0483] | 0.727 |
| D1_TO_D2 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0135 | [-0.0099, +0.0369] | 0.866 |
| D1_TO_D2 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0652 | [+0.0564, +0.0739] | 1.000 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0083 | [-0.0522, +0.0207] | 0.312 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0171 | [-0.0146, +0.0405] | 0.833 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | -0.0088 | [-0.0132, -0.0045] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0160 | [-0.0081, +0.0564] | 0.914 |
| D1_TO_D2 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0121 | [-0.0097, +0.0317] | 0.864 |
| D1_TO_D2 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0677 | [+0.0590, +0.0765] | 1.000 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0164 | [-0.0578, +0.0173] | 0.194 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0214 | [-0.0043, +0.0434] | 0.945 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | verifier_13_minus_lens_115 | seed_42_model | roc_auc | -0.0048 | [-0.0156, +0.0065] | 0.184 |
| D1_TO_D2 | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_0p1pct | +0.0960 | [+0.0540, +0.1176] | 1.000 |
| D1_TO_D2 | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_1pct | +0.0764 | [+0.0528, +0.1014] | 1.000 |
| D1_TO_D2 | verifier_13_minus_lens_115 | seed_42_model | precision_at_top_1pct | +0.0337 | [+0.0000, +0.0674] | 0.910 |
| D1_TO_D2 | verifier_13_minus_lens_v4_83 | seed_42_model | roc_auc | -0.0631 | [-0.0721, -0.0538] | 0.000 |
| D1_TO_D2 | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | +0.0234 | [-0.0164, +0.0711] | 0.876 |
| D1_TO_D2 | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | -0.0092 | [-0.0274, +0.0130] | 0.219 |
| D1_TO_D2 | verifier_13_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | verifier_13_minus_lens_v4_physics_core | seed_42_model | roc_auc | -0.0655 | [-0.0740, -0.0565] | 0.000 |
| D1_TO_D2 | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | +0.0142 | [-0.0234, +0.0322] | 0.816 |
| D1_TO_D2 | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | -0.0081 | [-0.0288, +0.0158] | 0.290 |
| D1_TO_D2 | verifier_13_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | roc_auc | -0.0042 | [-0.0073, -0.0012] | 0.004 |
| D1_TO_D2 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | -0.0126 | [-0.0355, +0.0337] | 0.396 |
| D1_TO_D2 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | +0.0092 | [-0.0063, +0.0290] | 0.871 |
| D1_TO_D2 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | roc_auc | -0.0026 | [-0.0055, +0.0005] | 0.044 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | -0.0081 | [-0.0229, +0.0099] | 0.197 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | +0.0022 | [-0.0124, +0.0223] | 0.653 |
| D1_TO_D2 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | +0.0017 | [+0.0014, +0.0021] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0042 | [-0.0098, +0.0223] | 0.620 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | -0.0016 | [-0.0076, +0.0243] | 0.610 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | roc_auc | -0.0041 | [-0.0079, -0.0002] | 0.016 |
| D2_TO_D1 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0249 | [-0.0519, +0.0016] | 0.031 |
| D2_TO_D1 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | recall_at_fpr_1pct | -0.0024 | [-0.0220, +0.0336] | 0.481 |
| D2_TO_D1 | fusion_lens_v4_83_fixed_0.5_minus_lens_v4_83_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0623 | [+0.0547, +0.0703] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0476 | [+0.0296, +0.0799] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0485 | [+0.0227, +0.0832] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | +0.0020 | [+0.0016, +0.0023] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0031 | [-0.0089, +0.0196] | 0.849 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0065 | [-0.0062, +0.0194] | 0.760 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | roc_auc | -0.0006 | [-0.0045, +0.0032] | 0.363 |
| D2_TO_D1 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | -0.0234 | [-0.0438, +0.0054] | 0.034 |
| D2_TO_D1 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | recall_at_fpr_1pct | -0.0053 | [-0.0249, +0.0296] | 0.501 |
| D2_TO_D1 | fusion_lens_v4_physics_core_fixed_0.5_minus_lens_v4_physics_core_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | roc_auc | +0.0563 | [+0.0486, +0.0643] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_0p1pct | +0.0514 | [+0.0314, +0.0737] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | recall_at_fpr_1pct | +0.0541 | [+0.0169, +0.0830] | 1.000 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected_minus_verifier_13_seedavg | seed_avg_rank | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_115 | seed_42_model | roc_auc | -0.1103 | [-0.1179, -0.1028] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_0p1pct | -0.1066 | [-0.1574, -0.0398] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_115 | seed_42_model | recall_at_fpr_1pct | -0.1932 | [-0.2348, -0.1438] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_115 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_v4_83 | seed_42_model | roc_auc | -0.0572 | [-0.0651, -0.0496] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | -0.0496 | [-0.0837, -0.0216] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | -0.0592 | [-0.0864, -0.0209] | 0.001 |
| D2_TO_D1 | verifier_13_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_v4_physics_core | seed_42_model | roc_auc | -0.0534 | [-0.0619, -0.0457] | 0.000 |
| D2_TO_D1 | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | -0.0463 | [-0.0648, -0.0214] | 0.001 |
| D2_TO_D1 | verifier_13_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | -0.0541 | [-0.0848, -0.0220] | 0.001 |
| D2_TO_D1 | verifier_13_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | roc_auc | +0.0078 | [+0.0049, +0.0107] | 1.000 |
| D2_TO_D1 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_0p1pct | +0.0158 | [-0.0176, +0.0418] | 0.721 |
| D2_TO_D1 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | recall_at_fpr_1pct | +0.0438 | [+0.0249, +0.0728] | 1.000 |
| D2_TO_D1 | lens_v4_83_plus_verifier_minus_lens_v4_83 | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | roc_auc | +0.0073 | [+0.0045, +0.0101] | 1.000 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_0p1pct | +0.0022 | [-0.0138, +0.0191] | 0.633 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | recall_at_fpr_1pct | +0.0176 | [+0.0013, +0.0494] | 0.980 |
| D2_TO_D1 | lens_v4_physics_core_plus_verifier_minus_lens_v4_physics_core | seed_42_model | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |

## 4. Source-validation-selected rank fusion

Fusion uses five-seed mean normalized ranks: `score = w * baseline + (1 - w) * verifier_13`, where `w` is chosen on source validation by maximizing worst-pipeline validation ROC-AUC (tie: overall validation ROC-AUC, then weight closer to 0.5, then smaller baseline weight). Fixed `w=0.5` is reported as an exploratory baseline. No target labels are used to choose `w`.

| Setting | Baseline | Selected w | Val worst AUC | Val overall AUC |
|---|---|---|---|---|
| MIXED | lens_v4_83 | 1.000 | 0.9490 | 0.9726 |
| MIXED | lens_v4_physics_core | 1.000 | 0.9452 | 0.9711 |
| D1_TO_D2 | lens_v4_83 | 1.000 | 0.9929 | 0.9929 |
| D1_TO_D2 | lens_v4_physics_core | 1.000 | 0.9928 | 0.9928 |
| D2_TO_D1 | lens_v4_83 | 0.950 | 0.9623 | 0.9623 |
| D2_TO_D1 | lens_v4_physics_core | 0.950 | 0.9586 | 0.9586 |

| Setting | Fusion model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top1% | R@top1% |
|---|---|---|---|---|---|---|---|
| MIXED | seedavg_rank_lens_v4_83 | 0.9746 | 0.9751 | 0.3906 | 0.6741 | 1.0000 | 0.0200 |
| MIXED | seedavg_rank_verifier_13 | 0.9297 | 0.9332 | 0.2237 | 0.4474 | 1.0000 | 0.0200 |
| MIXED | fusion_lens_v4_83_val_selected | 0.9746 | 0.9751 | 0.3906 | 0.6741 | 1.0000 | 0.0200 |
| MIXED | fusion_lens_v4_83_fixed_0.5 | 0.9638 | 0.9656 | 0.3652 | 0.6212 | 1.0000 | 0.0200 |
| MIXED | seedavg_rank_lens_v4_physics_core | 0.9730 | 0.9737 | 0.4011 | 0.6701 | 1.0000 | 0.0200 |
| MIXED | seedavg_rank_verifier_13 | 0.9297 | 0.9332 | 0.2237 | 0.4474 | 1.0000 | 0.0200 |
| MIXED | fusion_lens_v4_physics_core_val_selected | 0.9730 | 0.9737 | 0.4011 | 0.6701 | 1.0000 | 0.0200 |
| MIXED | fusion_lens_v4_physics_core_fixed_0.5 | 0.9628 | 0.9647 | 0.3591 | 0.6196 | 1.0000 | 0.0200 |
| D1_TO_D2 | seedavg_rank_lens_v4_83 | 0.8065 | 0.8217 | 0.1216 | 0.2098 | 1.0000 | 0.0200 |
| D1_TO_D2 | seedavg_rank_verifier_13 | 0.7413 | 0.7695 | 0.1299 | 0.1927 | 1.0000 | 0.0200 |
| D1_TO_D2 | fusion_lens_v4_83_val_selected | 0.8065 | 0.8217 | 0.1216 | 0.2098 | 1.0000 | 0.0200 |
| D1_TO_D2 | fusion_lens_v4_83_fixed_0.5 | 0.7994 | 0.8192 | 0.1281 | 0.2232 | 1.0000 | 0.0200 |
| D1_TO_D2 | seedavg_rank_lens_v4_physics_core | 0.8090 | 0.8251 | 0.1135 | 0.2140 | 1.0000 | 0.0200 |
| D1_TO_D2 | seedavg_rank_verifier_13 | 0.7413 | 0.7695 | 0.1299 | 0.1927 | 1.0000 | 0.0200 |
| D1_TO_D2 | fusion_lens_v4_physics_core_val_selected | 0.8090 | 0.8251 | 0.1135 | 0.2140 | 1.0000 | 0.0200 |
| D1_TO_D2 | fusion_lens_v4_physics_core_fixed_0.5 | 0.8002 | 0.8203 | 0.1295 | 0.2262 | 1.0000 | 0.0200 |
| D2_TO_D1 | seedavg_rank_lens_v4_83 | 0.8415 | 0.8491 | 0.1059 | 0.2088 | 1.0000 | 0.0200 |
| D2_TO_D1 | seedavg_rank_verifier_13 | 0.7810 | 0.7875 | 0.0541 | 0.1587 | 1.0000 | 0.0200 |
| D2_TO_D1 | fusion_lens_v4_83_val_selected | 0.8433 | 0.8519 | 0.1017 | 0.2072 | 1.0000 | 0.0200 |
| D2_TO_D1 | fusion_lens_v4_83_fixed_0.5 | 0.8375 | 0.8514 | 0.0810 | 0.2063 | 1.0000 | 0.0200 |
| D2_TO_D1 | seedavg_rank_lens_v4_physics_core | 0.8352 | 0.8432 | 0.1024 | 0.2063 | 1.0000 | 0.0200 |
| D2_TO_D1 | seedavg_rank_verifier_13 | 0.7810 | 0.7875 | 0.0541 | 0.1587 | 1.0000 | 0.0200 |
| D2_TO_D1 | fusion_lens_v4_physics_core_val_selected | 0.8372 | 0.8462 | 0.1055 | 0.2128 | 1.0000 | 0.0200 |
| D2_TO_D1 | fusion_lens_v4_physics_core_fixed_0.5 | 0.8346 | 0.8487 | 0.0790 | 0.2010 | 1.0000 | 0.0200 |

## 5. Interpretation and caveats

- These are simulated held-out splits (`raw_v3`), class-balanced, with pipeline diversity limited to D1/D2. They are not the official challenge test set.
- The verifier is a deliberately small hand-crafted physical model (fixed-centre SIS fit on detected stack peaks, 16-sector annular residuals). It ignores lens ellipticity, external shear, and PSF heterogeneity, so negative or weak results are informative about this small-scope implementation rather than about physical lens modeling in general.
- Peak-poor objects carry NaN in five peak-geometry fields; HistGB uses native missing-value handling, but the standalone verifier has no information for objects without at least two detected peaks.
- Bootstrap intervals that include zero do not establish an improvement; negative point estimates indicate degradation on these splits. Appended-model deltas are single-seed (seed 42) comparisons, while fusion deltas compare five-seed mean rank scores.
- v4-derived baselines and verifier feature choices were informed by prior v3 failure analysis (post-hoc/target-informed). Frozen splits are unchanged and no target-side fitting is used.
