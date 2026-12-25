# Second-Generation Physics-Informed Features (v4)

**Generated:** 2026-12-24 (script provenance commit `ac644f42e0829e4c96a9d2288dec36e7fd28ed7a`)

**Scope:** five HistGB seeds (42, 101, 202, 303, 404), frozen `raw_v3` splits, complete five-band objects. Metrics are held-out test metrics; uncertainty across seeds is mean ± sample SD. Seed-42 paired bootstrap deltas use stratified resampling (`n_boot=1000`, seed 42, strata `pipeline_code_class_code`).

## 1. Main retrieval summary

| Setting | Feature set | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top1% | R@top1% | P@top0.1% |
|---|---|---|---|---|---|---|---|---|---|
| MIXED | e1_56 | 56 | 0.9558 ± 0.0002 | 0.9559 | 0.2479 | 0.5420 | 1.0000 | 0.0200 | 1.0000 |
| MIXED | lens_115 | 115 | 0.9807 ± 0.0002 | 0.9813 | 0.5047 | 0.7304 | 1.0000 | 0.0200 | 1.0000 |
| MIXED | lens_physics_core | 90 | 0.9794 ± 0.0001 | 0.9800 | 0.4839 | 0.7167 | 1.0000 | 0.0200 | 1.0000 |
| MIXED | lens_v4_83 | 83 | 0.9741 ± 0.0001 | 0.9747 | 0.3657 | 0.6647 | 1.0000 | 0.0200 | 1.0000 |
| MIXED | lens_v3_v4_198 | 198 | 0.9854 ± 0.0001 | 0.9857 | 0.5075 | 0.7704 | 1.0000 | 0.0200 | 1.0000 |
| MIXED | lens_v4_physics_core | 67 | 0.9726 ± 0.0002 | 0.9733 | 0.3819 | 0.6554 | 1.0000 | 0.0200 | 1.0000 |
| D1_TO_D2 | e1_56 | 56 | 0.6393 ± 0.0014 | 0.6568 | 0.0230 | 0.0805 | 0.9663 | 0.0193 | 1.0000 |
| D1_TO_D2 | lens_115 | 115 | 0.7420 ± 0.0060 | 0.7469 | 0.0361 | 0.1210 | 0.9753 | 0.0195 | 1.0000 |
| D1_TO_D2 | lens_physics_core | 90 | 0.7620 ± 0.0021 | 0.7677 | 0.0622 | 0.1362 | 1.0000 | 0.0200 | 1.0000 |
| D1_TO_D2 | lens_v4_83 | 83 | 0.8038 ± 0.0014 | 0.8181 | 0.1094 | 0.2032 | 1.0000 | 0.0200 | 1.0000 |
| D1_TO_D2 | lens_v3_v4_198 | 198 | 0.8015 ± 0.0047 | 0.8093 | 0.0759 | 0.1763 | 0.9955 | 0.0199 | 1.0000 |
| D1_TO_D2 | lens_v4_physics_core | 67 | 0.8064 ± 0.0046 | 0.8217 | 0.1026 | 0.2076 | 1.0000 | 0.0200 | 1.0000 |
| D2_TO_D1 | e1_56 | 56 | 0.6722 ± 0.0102 | 0.6790 | 0.0241 | 0.0610 | 0.9689 | 0.0194 | 1.0000 |
| D2_TO_D1 | lens_115 | 115 | 0.8965 ± 0.0017 | 0.9057 | 0.1470 | 0.3468 | 1.0000 | 0.0200 | 1.0000 |
| D2_TO_D1 | lens_physics_core | 90 | 0.8799 ± 0.0038 | 0.8904 | 0.1211 | 0.3066 | 1.0000 | 0.0200 | 1.0000 |
| D2_TO_D1 | lens_v4_83 | 83 | 0.8400 ± 0.0024 | 0.8476 | 0.1029 | 0.2029 | 1.0000 | 0.0200 | 1.0000 |
| D2_TO_D1 | lens_v3_v4_198 | 198 | 0.9012 ± 0.0020 | 0.9092 | 0.1187 | 0.3630 | 1.0000 | 0.0200 | 1.0000 |
| D2_TO_D1 | lens_v4_physics_core | 67 | 0.8337 ± 0.0025 | 0.8416 | 0.1026 | 0.2006 | 1.0000 | 0.0200 | 1.0000 |

## 2. Paired seed deltas (candidate - lens_115)

| Setting | Candidate | Metric | Mean Δ | SD | Min | Max | frac > 0 |
|---|---|---|---|---|---|---|---|
| D1_TO_D2 | lens_v3_v4_198 | test_average_precision | +0.0624 | 0.0104 | +0.0490 | +0.0765 | 1.00 |
| D1_TO_D2 | lens_v3_v4_198 | test_precision_at_top_1pct | +0.0202 | 0.0094 | +0.0112 | +0.0337 | 1.00 |
| D1_TO_D2 | lens_v3_v4_198 | test_recall_at_fpr_0p1pct | +0.0399 | 0.0160 | +0.0214 | +0.0549 | 1.00 |
| D1_TO_D2 | lens_v3_v4_198 | test_recall_at_fpr_1pct | +0.0552 | 0.0147 | +0.0324 | +0.0679 | 1.00 |
| D1_TO_D2 | lens_v3_v4_198 | test_recall_at_top_1pct | +0.0004 | 0.0002 | +0.0002 | +0.0007 | 1.00 |
| D1_TO_D2 | lens_v3_v4_198 | test_roc_auc | +0.0594 | 0.0095 | +0.0488 | +0.0739 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_average_precision | +0.0711 | 0.0061 | +0.0668 | +0.0816 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_precision_at_top_1pct | +0.0247 | 0.0146 | +0.0112 | +0.0449 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_recall_at_fpr_0p1pct | +0.0734 | 0.0062 | +0.0661 | +0.0832 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_recall_at_fpr_1pct | +0.0821 | 0.0065 | +0.0724 | +0.0879 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_recall_at_top_1pct | +0.0005 | 0.0003 | +0.0002 | +0.0009 | 1.00 |
| D1_TO_D2 | lens_v4_83 | test_roc_auc | +0.0618 | 0.0055 | +0.0567 | +0.0708 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_average_precision | +0.0748 | 0.0078 | +0.0640 | +0.0851 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_precision_at_top_1pct | +0.0247 | 0.0146 | +0.0112 | +0.0449 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_recall_at_fpr_0p1pct | +0.0665 | 0.0152 | +0.0416 | +0.0818 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_recall_at_fpr_1pct | +0.0865 | 0.0057 | +0.0807 | +0.0938 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_recall_at_top_1pct | +0.0005 | 0.0003 | +0.0002 | +0.0009 | 1.00 |
| D1_TO_D2 | lens_v4_physics_core | test_roc_auc | +0.0644 | 0.0074 | +0.0534 | +0.0723 | 1.00 |
| D2_TO_D1 | lens_v3_v4_198 | test_average_precision | +0.0034 | 0.0015 | +0.0010 | +0.0049 | 1.00 |
| D2_TO_D1 | lens_v3_v4_198 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v3_v4_198 | test_recall_at_fpr_0p1pct | -0.0283 | 0.0259 | -0.0645 | +0.0080 | 0.20 |
| D2_TO_D1 | lens_v3_v4_198 | test_recall_at_fpr_1pct | +0.0162 | 0.0350 | -0.0260 | +0.0503 | 0.60 |
| D2_TO_D1 | lens_v3_v4_198 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v3_v4_198 | test_roc_auc | +0.0047 | 0.0014 | +0.0033 | +0.0068 | 1.00 |
| D2_TO_D1 | lens_v4_83 | test_average_precision | -0.0582 | 0.0042 | -0.0646 | -0.0542 | 0.00 |
| D2_TO_D1 | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_83 | test_recall_at_fpr_0p1pct | -0.0441 | 0.0250 | -0.0812 | -0.0205 | 0.00 |
| D2_TO_D1 | lens_v4_83 | test_recall_at_fpr_1pct | -0.1439 | 0.0133 | -0.1629 | -0.1300 | 0.00 |
| D2_TO_D1 | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_83 | test_roc_auc | -0.0564 | 0.0035 | -0.0613 | -0.0531 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_average_precision | -0.0641 | 0.0034 | -0.0679 | -0.0586 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_recall_at_fpr_0p1pct | -0.0444 | 0.0246 | -0.0777 | -0.0158 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_recall_at_fpr_1pct | -0.1462 | 0.0103 | -0.1556 | -0.1318 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| D2_TO_D1 | lens_v4_physics_core | test_roc_auc | -0.0628 | 0.0040 | -0.0674 | -0.0569 | 0.00 |
| MIXED | lens_v3_v4_198 | test_average_precision | +0.0044 | 0.0003 | +0.0040 | +0.0049 | 1.00 |
| MIXED | lens_v3_v4_198 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v3_v4_198 | test_recall_at_fpr_0p1pct | +0.0028 | 0.0144 | -0.0199 | +0.0199 | 0.80 |
| MIXED | lens_v3_v4_198 | test_recall_at_fpr_1pct | +0.0400 | 0.0127 | +0.0210 | +0.0566 | 1.00 |
| MIXED | lens_v3_v4_198 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v3_v4_198 | test_roc_auc | +0.0047 | 0.0003 | +0.0043 | +0.0051 | 1.00 |
| MIXED | lens_v4_83 | test_average_precision | -0.0067 | 0.0002 | -0.0069 | -0.0063 | 0.00 |
| MIXED | lens_v4_83 | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_83 | test_recall_at_fpr_0p1pct | -0.1390 | 0.0210 | -0.1709 | -0.1188 | 0.00 |
| MIXED | lens_v4_83 | test_recall_at_fpr_1pct | -0.0657 | 0.0067 | -0.0746 | -0.0570 | 0.00 |
| MIXED | lens_v4_83 | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_83 | test_roc_auc | -0.0065 | 0.0002 | -0.0067 | -0.0062 | 0.00 |
| MIXED | lens_v4_physics_core | test_average_precision | -0.0080 | 0.0003 | -0.0084 | -0.0077 | 0.00 |
| MIXED | lens_v4_physics_core | test_precision_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_physics_core | test_recall_at_fpr_0p1pct | -0.1228 | 0.0218 | -0.1486 | -0.0932 | 0.00 |
| MIXED | lens_v4_physics_core | test_recall_at_fpr_1pct | -0.0750 | 0.0084 | -0.0838 | -0.0652 | 0.00 |
| MIXED | lens_v4_physics_core | test_recall_at_top_1pct | +0.0000 | 0.0000 | +0.0000 | +0.0000 | 0.00 |
| MIXED | lens_v4_physics_core | test_roc_auc | -0.0081 | 0.0003 | -0.0084 | -0.0077 | 0.00 |

## 3. Seed-42 paired stratified bootstrap

| Setting | Candidate | Metric | Δ | 95% CI | frac > 0 |
|---|---|---|---|---|---|
| MIXED | lens_v4_83 | roc_auc | -0.0065 | [-0.0079, -0.0050] | 0.000 |
| MIXED | lens_v4_83 | recall_at_fpr_0p1pct | -0.1465 | [-0.2480, -0.0491] | 0.000 |
| MIXED | lens_v4_83 | recall_at_fpr_1pct | -0.0645 | [-0.0980, -0.0343] | 0.000 |
| MIXED | lens_v4_83 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | lens_v3_v4_198 | roc_auc | +0.0048 | [+0.0041, +0.0056] | 1.000 |
| MIXED | lens_v3_v4_198 | recall_at_fpr_0p1pct | +0.0199 | [-0.0258, +0.0612] | 0.801 |
| MIXED | lens_v3_v4_198 | recall_at_fpr_1pct | +0.0393 | [+0.0189, +0.0644] | 0.999 |
| MIXED | lens_v3_v4_198 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | lens_v4_physics_core | roc_auc | -0.0082 | [-0.0097, -0.0066] | 0.000 |
| MIXED | lens_v4_physics_core | recall_at_fpr_0p1pct | -0.1264 | [-0.2206, -0.0546] | 0.000 |
| MIXED | lens_v4_physics_core | recall_at_fpr_1pct | -0.0823 | [-0.1116, -0.0482] | 0.000 |
| MIXED | lens_v4_physics_core | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | lens_v4_83 | roc_auc | +0.0583 | [+0.0489, +0.0673] | 1.000 |
| D1_TO_D2 | lens_v4_83 | recall_at_fpr_0p1pct | +0.0726 | [+0.0184, +0.1070] | 0.994 |
| D1_TO_D2 | lens_v4_83 | recall_at_fpr_1pct | +0.0857 | [+0.0616, +0.1077] | 1.000 |
| D1_TO_D2 | lens_v4_83 | precision_at_top_1pct | +0.0337 | [+0.0000, +0.0674] | 0.910 |
| D1_TO_D2 | lens_v3_v4_198 | roc_auc | +0.0566 | [+0.0506, +0.0625] | 1.000 |
| D1_TO_D2 | lens_v3_v4_198 | recall_at_fpr_0p1pct | +0.0513 | [-0.0059, +0.0722] | 0.958 |
| D1_TO_D2 | lens_v3_v4_198 | recall_at_fpr_1pct | +0.0665 | [+0.0402, +0.0915] | 1.000 |
| D1_TO_D2 | lens_v3_v4_198 | precision_at_top_1pct | +0.0225 | [-0.0225, +0.0674] | 0.774 |
| D1_TO_D2 | lens_v4_physics_core | roc_auc | +0.0607 | [+0.0514, +0.0696] | 1.000 |
| D1_TO_D2 | lens_v4_physics_core | recall_at_fpr_0p1pct | +0.0818 | [+0.0524, +0.1088] | 1.000 |
| D1_TO_D2 | lens_v4_physics_core | recall_at_fpr_1pct | +0.0845 | [+0.0589, +0.1088] | 1.000 |
| D1_TO_D2 | lens_v4_physics_core | precision_at_top_1pct | +0.0337 | [+0.0000, +0.0674] | 0.910 |
| D2_TO_D1 | lens_v4_83 | roc_auc | -0.0531 | [-0.0586, -0.0473] | 0.000 |
| D2_TO_D1 | lens_v4_83 | recall_at_fpr_0p1pct | -0.0570 | [-0.1068, +0.0085] | 0.046 |
| D2_TO_D1 | lens_v4_83 | recall_at_fpr_1pct | -0.1340 | [-0.1743, -0.0884] | 0.000 |
| D2_TO_D1 | lens_v4_83 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | lens_v3_v4_198 | roc_auc | +0.0068 | [+0.0042, +0.0096] | 1.000 |
| D2_TO_D1 | lens_v3_v4_198 | recall_at_fpr_0p1pct | -0.0645 | [-0.1022, -0.0067] | 0.017 |
| D2_TO_D1 | lens_v3_v4_198 | recall_at_fpr_1pct | -0.0260 | [-0.0523, +0.0151] | 0.156 |
| D2_TO_D1 | lens_v3_v4_198 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | lens_v4_physics_core | roc_auc | -0.0569 | [-0.0626, -0.0507] | 0.000 |
| D2_TO_D1 | lens_v4_physics_core | recall_at_fpr_0p1pct | -0.0603 | [-0.1068, +0.0062] | 0.046 |
| D2_TO_D1 | lens_v4_physics_core | recall_at_fpr_1pct | -0.1391 | [-0.1801, -0.0921] | 0.000 |
| D2_TO_D1 | lens_v4_physics_core | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |

## 4. Feature-group ablations (5-seed mean)

Ablations not run yet.

## 5. Caveats

- These are simulated held-out splits (`raw_v3`), not the official challenge test set; pipeline diversity is only D1/D2.
- Cross-band SED-ratio features are sensitive to per-band flux calibration by design; morphology/arc/scale features are affine-calibration invariant.
- v4 features were designed after inspecting v3 retrieval failure modes; v4 test gains are therefore post-hoc/target-informed and are not a clean prospective estimate. The frozen splits are unchanged.
- No values here are directly comparable to the official challenge metric until its schema and prevalence are known.
