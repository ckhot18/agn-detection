# Masked-Band v4 Multi-Seed Evaluation (All 199,996 Objects)

**Generated:** 2026-12-25 (script provenance commit `956af0abf6a9394d49beffe3c4af0cc4ef978f62`)

**Scope:** all 199,996 raw_v3 objects (119,049 complete five-band + 80,947 incomplete-band); frozen all-object splits; five HistGB seeds (42, 101, 202, 303, 404); uncertainty across seeds is mean ± sample SD. Seed-42 paired stratified bootstrap deltas use `n_boot=1000`, seed 42, strata `pipeline_code_class_code`.

## 1. Held-out retrieval summary (five-seed mean ± SD)

| Setting | Variant | Test subset | n | ROC-AUC | R@1%FPR | P@top1% | R@top1% | bal_acc @ val th |
|---|---|---|---|---|---|---|---|---|
| ALL_MIXED | complete_only | complete | 17859 | 0.9741 ± 0.0001 | 0.6647 ± 0.0064 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.9142 ± 0.0010 |
| ALL_MIXED | complete_only | incomplete | 12144 | 0.9579 ± 0.0006 | 0.5050 ± 0.0093 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.8824 ± 0.0033 |
| ALL_MIXED | complete_only | all | 30003 | 0.9672 ± 0.0003 | 0.5754 ± 0.0060 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.9013 ± 0.0018 |
| ALL_MIXED | combined_masked | complete | 17859 | 0.9735 ± 0.0001 | 0.6510 ± 0.0051 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.9130 ± 0.0010 |
| ALL_MIXED | combined_masked | incomplete | 12144 | 0.9660 ± 0.0003 | 0.5691 ± 0.0047 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.9006 ± 0.0012 |
| ALL_MIXED | combined_masked | all | 30003 | 0.9705 ± 0.0001 | 0.6168 ± 0.0033 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.9080 ± 0.0008 |
| ALL_D1_TO_D2 | complete_only | complete | 8902 | 0.8038 ± 0.0014 | 0.2032 ± 0.0026 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.6639 ± 0.0084 |
| ALL_D1_TO_D2 | complete_only | incomplete | 6099 | 0.7767 ± 0.0053 | 0.1462 ± 0.0128 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.5976 ± 0.0049 |
| ALL_D1_TO_D2 | complete_only | all | 15001 | 0.7886 ± 0.0033 | 0.1617 ± 0.0077 | 0.9987 ± 0.0030 | 0.0200 ± 0.0001 | 0.6370 ± 0.0063 |
| ALL_D1_TO_D2 | combined_masked | complete | 8902 | 0.8141 ± 0.0020 | 0.2153 ± 0.0106 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.6738 ± 0.0112 |
| ALL_D1_TO_D2 | combined_masked | incomplete | 6099 | 0.7965 ± 0.0019 | 0.2172 ± 0.0106 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.6281 ± 0.0112 |
| ALL_D1_TO_D2 | combined_masked | all | 15001 | 0.8066 ± 0.0017 | 0.2178 ± 0.0074 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.6552 ± 0.0111 |
| ALL_D2_TO_D1 | complete_only | complete | 8957 | 0.8400 ± 0.0024 | 0.2029 ± 0.0124 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.7603 ± 0.0032 |
| ALL_D2_TO_D1 | complete_only | incomplete | 6045 | 0.8201 ± 0.0066 | 0.2364 ± 0.0102 | 1.0000 ± 0.0000 | 0.0199 ± 0.0000 | 0.7427 ± 0.0076 |
| ALL_D2_TO_D1 | complete_only | all | 15002 | 0.8318 ± 0.0041 | 0.2174 ± 0.0103 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.7531 ± 0.0049 |
| ALL_D2_TO_D1 | combined_masked | complete | 8957 | 0.8464 ± 0.0026 | 0.1995 ± 0.0067 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.7674 ± 0.0037 |
| ALL_D2_TO_D1 | combined_masked | incomplete | 6045 | 0.8315 ± 0.0048 | 0.1925 ± 0.0062 | 1.0000 ± 0.0000 | 0.0199 ± 0.0000 | 0.7556 ± 0.0047 |
| ALL_D2_TO_D1 | combined_masked | all | 15002 | 0.8407 ± 0.0034 | 0.1992 ± 0.0052 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 | 0.7626 ± 0.0039 |

## 2. Seed-42 paired delta: combined_masked - complete_only

| Setting | Subset | Metric | Δ | 95% CI | frac > 0 |
|---|---|---|---|---|---|
| ALL_MIXED | all | roc_auc | +0.0032 | [+0.0026, +0.0037] | 1.000 |
| ALL_MIXED | all | average_precision | +0.0035 | [+0.0028, +0.0042] | 1.000 |
| ALL_MIXED | all | recall_at_fpr_1pct | +0.0465 | [+0.0244, +0.0674] | 1.000 |
| ALL_MIXED | all | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_MIXED | complete | roc_auc | -0.0006 | [-0.0011, -0.0001] | 0.006 |
| ALL_MIXED | complete | average_precision | -0.0006 | [-0.0011, -0.0000] | 0.025 |
| ALL_MIXED | complete | recall_at_fpr_1pct | -0.0205 | [-0.0315, +0.0055] | 0.084 |
| ALL_MIXED | complete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_MIXED | incomplete | roc_auc | +0.0076 | [+0.0062, +0.0089] | 1.000 |
| ALL_MIXED | incomplete | average_precision | +0.0079 | [+0.0063, +0.0094] | 1.000 |
| ALL_MIXED | incomplete | recall_at_fpr_1pct | +0.0512 | [+0.0175, +0.0896] | 0.997 |
| ALL_MIXED | incomplete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_D1_TO_D2 | all | roc_auc | +0.0178 | [+0.0147, +0.0208] | 1.000 |
| ALL_D1_TO_D2 | all | average_precision | +0.0260 | [+0.0216, +0.0304] | 1.000 |
| ALL_D1_TO_D2 | all | recall_at_fpr_1pct | +0.0516 | [+0.0283, +0.0695] | 1.000 |
| ALL_D1_TO_D2 | all | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0200] | 0.225 |
| ALL_D1_TO_D2 | complete | roc_auc | +0.0083 | [+0.0049, +0.0114] | 1.000 |
| ALL_D1_TO_D2 | complete | average_precision | +0.0087 | [+0.0050, +0.0124] | 1.000 |
| ALL_D1_TO_D2 | complete | recall_at_fpr_1pct | -0.0036 | [-0.0209, +0.0169] | 0.393 |
| ALL_D1_TO_D2 | complete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_D1_TO_D2 | incomplete | roc_auc | +0.0210 | [+0.0158, +0.0263] | 1.000 |
| ALL_D1_TO_D2 | incomplete | average_precision | +0.0301 | [+0.0231, +0.0377] | 1.000 |
| ALL_D1_TO_D2 | incomplete | recall_at_fpr_1pct | +0.0619 | [+0.0331, +0.1035] | 1.000 |
| ALL_D1_TO_D2 | incomplete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_D2_TO_D1 | all | roc_auc | +0.0082 | [+0.0060, +0.0101] | 1.000 |
| ALL_D2_TO_D1 | all | average_precision | +0.0014 | [-0.0009, +0.0034] | 0.884 |
| ALL_D2_TO_D1 | all | recall_at_fpr_1pct | -0.0247 | [-0.0420, -0.0155] | 0.000 |
| ALL_D2_TO_D1 | all | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_D2_TO_D1 | complete | roc_auc | +0.0064 | [+0.0042, +0.0086] | 1.000 |
| ALL_D2_TO_D1 | complete | average_precision | +0.0018 | [-0.0006, +0.0039] | 0.928 |
| ALL_D2_TO_D1 | complete | recall_at_fpr_1pct | -0.0165 | [-0.0329, +0.0009] | 0.031 |
| ALL_D2_TO_D1 | complete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| ALL_D2_TO_D1 | incomplete | roc_auc | +0.0096 | [+0.0057, +0.0135] | 1.000 |
| ALL_D2_TO_D1 | incomplete | average_precision | -0.0005 | [-0.0046, +0.0037] | 0.441 |
| ALL_D2_TO_D1 | incomplete | recall_at_fpr_1pct | -0.0475 | [-0.0768, -0.0160] | 0.001 |
| ALL_D2_TO_D1 | incomplete | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |

## 3. Incomplete-test AUC by available band count (five-seed mean)

| Setting | n_bands | Variant | n | ROC-AUC mean | ROC-AUC SD |
|---|---|---|---|---|---|
| ALL_D1_TO_D2 | 2 | combined_masked | 125 | 0.6821 | 0.0126 |
| ALL_D1_TO_D2 | 2 | complete_only | 125 | 0.6629 | 0.0141 |
| ALL_D1_TO_D2 | 3 | combined_masked | 1133 | 0.8052 | 0.0024 |
| ALL_D1_TO_D2 | 3 | complete_only | 1133 | 0.7767 | 0.0051 |
| ALL_D1_TO_D2 | 4 | combined_masked | 4834 | 0.7975 | 0.0020 |
| ALL_D1_TO_D2 | 4 | complete_only | 4834 | 0.7843 | 0.0052 |
| ALL_D2_TO_D1 | 2 | combined_masked | 139 | 0.8215 | 0.0057 |
| ALL_D2_TO_D1 | 2 | complete_only | 139 | 0.8175 | 0.0092 |
| ALL_D2_TO_D1 | 3 | combined_masked | 1091 | 0.8262 | 0.0055 |
| ALL_D2_TO_D1 | 3 | complete_only | 1091 | 0.8113 | 0.0081 |
| ALL_D2_TO_D1 | 4 | combined_masked | 4811 | 0.8336 | 0.0046 |
| ALL_D2_TO_D1 | 4 | complete_only | 4811 | 0.8254 | 0.0059 |
| ALL_MIXED | 2 | combined_masked | 264 | 0.9459 | 0.0017 |
| ALL_MIXED | 2 | complete_only | 264 | 0.9074 | 0.0070 |
| ALL_MIXED | 3 | combined_masked | 2224 | 0.9642 | 0.0003 |
| ALL_MIXED | 3 | complete_only | 2224 | 0.9495 | 0.0010 |
| ALL_MIXED | 4 | combined_masked | 9645 | 0.9668 | 0.0003 |
| ALL_MIXED | 4 | complete_only | 9645 | 0.9630 | 0.0004 |

## 4. Caveats

- Missing bands in raw_v3 are not guaranteed missing completely at random; masked performance describes this dataset's missingness pattern, not arbitrary real-world dropout.
- The complete-only baseline imputes incomplete test rows with fixed complete-training medians; combined_masked can exploit missingness indicators natively via HistGB NaN routing.
- Complete-only validation thresholds are selected on complete validation rows while combined_masked thresholds use all validation rows; the resulting threshold transfer is reported on held-out test subsets. Source thresholds should not be assumed portable.
- v4 features were designed after the v3 retrieval audit (post-hoc/target-informed); the frozen splits are unchanged but these gains are not a prospective estimate.
- Complete and incomplete test splits are class-balanced by the frozen split protocol; precision at top budgets is prevalence-independent only for the budget itself, not for thresholded precision.
