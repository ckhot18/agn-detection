# v4 Feature Ensembles and Reliability-Gated CNN Fusion

**Generated:** 2026-12-25 (provenance commit `b883a0454f6178c938a3998137550e2a786c4b10`)

**Scope:** frozen `raw_v3` complete-object test splits; five-seed HistGB feature ensembles (seeds 42/101/202/303/404) and three-seed dihedral-TTA CNN ensemble (seeds 42/101/202). All target-test comparisons are exploratory/post-hoc; the feature-ensemble candidate is chosen using source validation only and the reliability gate has no fitted parameters. Seed-42 paired stratified bootstrap deltas use `n_boot=1000`, strata `pipeline_code_class_code`.

## 1. Source-validation selection of feature ensemble

| Setting | Selected candidate | Val worst-pipeline AUC | Val overall AUC | Components | Features | Validation pipelines |
|---|---|---|---|---|---|---|
| MIXED | val_optimized_all6 | 0.9689 | 0.9856 | 2 | 344 | D1,D2 |
| D1_TO_D2 | val_optimized_all6 | 0.9975 | 0.9975 | 2 | 403 | D1 |
| D2_TO_D1 | val_optimized_all6 | 0.9765 | 0.9765 | 3 | 344 | D2 |

Selection rule applied here: maximize worst pipeline-specific source-validation ROC-AUC; tie by overall source-validation ROC-AUC, then fewer components, fewer features, and candidate name. The candidate pool and rule were specified for this benchmark; the broader v4 program is post-hoc/target-informed and the held-out test splits were used to evaluate (not select) candidates.

### Validation candidate table

| Setting | Candidate | Kind | Val D1 | Val D2 | Val worst | Val overall | Components | Features | Selected |
|---|---|---|---|---|---|---|---|---|---|
| MIXED | single_e1_56 | single | 0.9810 | 0.9130 | 0.9130 | 0.9543 | 1 | 56 | no |
| MIXED | single_lens_115 | single | 0.9946 | 0.9578 | 0.9578 | 0.9809 | 1 | 115 | no |
| MIXED | single_lens_physics_core | single | 0.9944 | 0.9556 | 0.9556 | 0.9801 | 1 | 90 | no |
| MIXED | single_lens_v4_83 | single | 0.9891 | 0.9490 | 0.9490 | 0.9726 | 1 | 83 | no |
| MIXED | single_lens_v3_v4_198 | single | 0.9954 | 0.9687 | 0.9687 | 0.9852 | 1 | 198 | no |
| MIXED | single_lens_v4_physics_core | single | 0.9889 | 0.9452 | 0.9452 | 0.9711 | 1 | 67 | no |
| MIXED | equal_main4 | equal | 0.9942 | 0.9638 | 0.9638 | 0.9826 | 4 | 463 | no |
| MIXED | equal_v4_family3 | equal | 0.9928 | 0.9589 | 0.9589 | 0.9795 | 3 | 348 | no |
| MIXED | equal_all6 | equal | 0.9945 | 0.9648 | 0.9648 | 0.9832 | 6 | 609 | no |
| MIXED | val_optimized_all6 | validation_weighted | 0.9956 | 0.9689 | 0.9689 | 0.9856 | 2 | 344 | yes |
| D1_TO_D2 | single_e1_56 | single | 0.9887 | NA | 0.9887 | 0.9887 | 1 | 56 | no |
| D1_TO_D2 | single_lens_115 | single | 0.9969 | NA | 0.9969 | 0.9969 | 1 | 115 | no |
| D1_TO_D2 | single_lens_physics_core | single | 0.9969 | NA | 0.9969 | 0.9969 | 1 | 90 | no |
| D1_TO_D2 | single_lens_v4_83 | single | 0.9929 | NA | 0.9929 | 0.9929 | 1 | 83 | no |
| D1_TO_D2 | single_lens_v3_v4_198 | single | 0.9973 | NA | 0.9973 | 0.9973 | 1 | 198 | no |
| D1_TO_D2 | single_lens_v4_physics_core | single | 0.9928 | NA | 0.9928 | 0.9928 | 1 | 67 | no |
| D1_TO_D2 | equal_main4 | equal | 0.9964 | NA | 0.9964 | 0.9964 | 4 | 463 | no |
| D1_TO_D2 | equal_v4_family3 | equal | 0.9952 | NA | 0.9952 | 0.9952 | 3 | 348 | no |
| D1_TO_D2 | equal_all6 | equal | 0.9967 | NA | 0.9967 | 0.9967 | 6 | 609 | no |
| D1_TO_D2 | val_optimized_all6 | validation_weighted | 0.9975 | NA | 0.9975 | 0.9975 | 2 | 403 | yes |
| D2_TO_D1 | single_e1_56 | single | NA | 0.9315 | 0.9315 | 0.9315 | 1 | 56 | no |
| D2_TO_D1 | single_lens_115 | single | NA | 0.9661 | 0.9661 | 0.9661 | 1 | 115 | no |
| D2_TO_D1 | single_lens_physics_core | single | NA | 0.9651 | 0.9651 | 0.9651 | 1 | 90 | no |
| D2_TO_D1 | single_lens_v4_83 | single | NA | 0.9623 | 0.9623 | 0.9623 | 1 | 83 | no |
| D2_TO_D1 | single_lens_v3_v4_198 | single | NA | 0.9761 | 0.9761 | 0.9761 | 1 | 198 | no |
| D2_TO_D1 | single_lens_v4_physics_core | single | NA | 0.9586 | 0.9586 | 0.9586 | 1 | 67 | no |
| D2_TO_D1 | equal_main4 | equal | NA | 0.9727 | 0.9727 | 0.9727 | 4 | 463 | no |
| D2_TO_D1 | equal_v4_family3 | equal | NA | 0.9696 | 0.9696 | 0.9696 | 3 | 348 | no |
| D2_TO_D1 | equal_all6 | equal | NA | 0.9733 | 0.9733 | 0.9733 | 6 | 609 | no |
| D2_TO_D1 | val_optimized_all6 | validation_weighted | NA | 0.9765 | 0.9765 | 0.9765 | 3 | 344 | yes |

## 2. Held-out test retrieval summary

| Setting | Model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top0.1% | P@top1% | R@top1% | Mean CNN weight |
|---|---|---|---|---|---|---|---|---|---|
| MIXED | feature_selected::val_optimized_all6 | 0.9858 | 0.9862 | 0.5497 | 0.7750 | 1.0000 | 1.0000 | 0.0200 | NA |
| MIXED | single_lens_115 | 0.9810 | 0.9817 | 0.5188 | 0.7312 | 1.0000 | 1.0000 | 0.0200 | NA |
| MIXED | single_lens_v4_83 | 0.9746 | 0.9751 | 0.3906 | 0.6741 | 1.0000 | 1.0000 | 0.0200 | NA |
| MIXED | cnn_tta_ensemble | 0.9909 | 0.9908 | 0.5664 | 0.8280 | 1.0000 | 1.0000 | 0.0200 | 1.000 |
| MIXED | fixed_0.5 | 0.9922 | 0.9922 | 0.6541 | 0.8493 | 1.0000 | 1.0000 | 0.0200 | 0.500 |
| MIXED | agreement_weighted | 0.9920 | 0.9920 | 0.6144 | 0.8489 | 1.0000 | 1.0000 | 0.0200 | 0.922 |
| MIXED | reliability_weighted | 0.9891 | 0.9893 | 0.5868 | 0.8131 | 1.0000 | 1.0000 | 0.0200 | 0.249 |
| D1_TO_D2 | feature_selected::val_optimized_all6 | 0.8002 | 0.8092 | 0.0976 | 0.1763 | 1.0000 | 1.0000 | 0.0200 | NA |
| D1_TO_D2 | single_lens_115 | 0.7447 | 0.7503 | 0.0330 | 0.1272 | 1.0000 | 0.9888 | 0.0198 | NA |
| D1_TO_D2 | single_lens_v4_83 | 0.8065 | 0.8217 | 0.1216 | 0.2098 | 1.0000 | 1.0000 | 0.0200 | NA |
| D1_TO_D2 | cnn_tta_ensemble | 0.6741 | 0.6966 | 0.0092 | 0.1009 | 0.8889 | 0.8652 | 0.0173 | 1.000 |
| D1_TO_D2 | fixed_0.5 | 0.7660 | 0.7868 | 0.0951 | 0.1877 | 1.0000 | 1.0000 | 0.0200 | 0.500 |
| D1_TO_D2 | agreement_weighted | 0.7508 | 0.7719 | 0.0843 | 0.1650 | 1.0000 | 1.0000 | 0.0200 | 0.802 |
| D1_TO_D2 | reliability_weighted | 0.7746 | 0.7903 | 0.0375 | 0.1781 | 1.0000 | 0.9888 | 0.0198 | 0.342 |
| D2_TO_D1 | feature_selected::val_optimized_all6 | 0.8993 | 0.9061 | 0.1028 | 0.3390 | 1.0000 | 1.0000 | 0.0200 | NA |
| D2_TO_D1 | single_lens_115 | 0.8980 | 0.9073 | 0.1767 | 0.3468 | 1.0000 | 1.0000 | 0.0200 | NA |
| D2_TO_D1 | single_lens_v4_83 | 0.8415 | 0.8491 | 0.1059 | 0.2088 | 1.0000 | 1.0000 | 0.0200 | NA |
| D2_TO_D1 | cnn_tta_ensemble | 0.5671 | 0.5887 | 0.0151 | 0.0412 | 1.0000 | 0.9111 | 0.0183 | 1.000 |
| D2_TO_D1 | fixed_0.5 | 0.7904 | 0.7829 | 0.0414 | 0.1222 | 1.0000 | 0.9889 | 0.0198 | 0.500 |
| D2_TO_D1 | agreement_weighted | 0.7972 | 0.7795 | 0.0327 | 0.0961 | 1.0000 | 0.9778 | 0.0196 | 0.737 |
| D2_TO_D1 | reliability_weighted | 0.7826 | 0.7764 | 0.0252 | 0.0824 | 1.0000 | 0.9778 | 0.0196 | 0.361 |

## 3. Seed-42 paired bootstrap deltas

| Setting | Comparison | Metric | Δ | 95% CI | frac > 0 |
|---|---|---|---|---|---|
| MIXED | feature_selected_minus_single_lens_115 | roc_auc | +0.0048 | [+0.0042, +0.0054] | 1.000 |
| MIXED | feature_selected_minus_single_lens_115 | recall_at_fpr_0p1pct | +0.0309 | [-0.0351, +0.0912] | 0.842 |
| MIXED | feature_selected_minus_single_lens_115 | recall_at_fpr_1pct | +0.0437 | [+0.0235, +0.0650] | 1.000 |
| MIXED | feature_selected_minus_single_lens_115 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | reliability_weighted_minus_feature_selected | roc_auc | +0.0033 | [+0.0029, +0.0038] | 1.000 |
| MIXED | reliability_weighted_minus_feature_selected | recall_at_fpr_0p1pct | +0.0371 | [-0.0382, +0.1116] | 0.929 |
| MIXED | reliability_weighted_minus_feature_selected | recall_at_fpr_1pct | +0.0381 | [+0.0240, +0.0545] | 1.000 |
| MIXED | reliability_weighted_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | fixed_0.5_minus_feature_selected | roc_auc | +0.0064 | [+0.0057, +0.0070] | 1.000 |
| MIXED | fixed_0.5_minus_feature_selected | recall_at_fpr_0p1pct | +0.1043 | [+0.0225, +0.1813] | 0.995 |
| MIXED | fixed_0.5_minus_feature_selected | recall_at_fpr_1pct | +0.0744 | [+0.0533, +0.0887] | 1.000 |
| MIXED | fixed_0.5_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | agreement_weighted_minus_feature_selected | roc_auc | +0.0062 | [+0.0053, +0.0072] | 1.000 |
| MIXED | agreement_weighted_minus_feature_selected | recall_at_fpr_0p1pct | +0.0646 | [-0.0357, +0.1526] | 0.935 |
| MIXED | agreement_weighted_minus_feature_selected | recall_at_fpr_1pct | +0.0739 | [+0.0492, +0.0928] | 1.000 |
| MIXED | agreement_weighted_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | reliability_weighted_minus_fixed_0.5 | roc_auc | -0.0031 | [-0.0035, -0.0027] | 0.000 |
| MIXED | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_0p1pct | -0.0672 | [-0.1046, +0.0021] | 0.039 |
| MIXED | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_1pct | -0.0362 | [-0.0488, -0.0180] | 0.000 |
| MIXED | reliability_weighted_minus_fixed_0.5 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | reliability_weighted_minus_agreement_weighted | roc_auc | -0.0029 | [-0.0035, -0.0023] | 0.000 |
| MIXED | reliability_weighted_minus_agreement_weighted | recall_at_fpr_0p1pct | -0.0275 | [-0.0882, +0.0353] | 0.216 |
| MIXED | reliability_weighted_minus_agreement_weighted | recall_at_fpr_1pct | -0.0358 | [-0.0526, -0.0146] | 0.000 |
| MIXED | reliability_weighted_minus_agreement_weighted | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| MIXED | cnn_tta_ensemble_minus_feature_selected | roc_auc | +0.0051 | [+0.0041, +0.0061] | 1.000 |
| MIXED | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_0p1pct | +0.0167 | [-0.0570, +0.1416] | 0.725 |
| MIXED | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_1pct | +0.0530 | [+0.0248, +0.0764] | 1.000 |
| MIXED | cnn_tta_ensemble_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | feature_selected_minus_single_lens_115 | roc_auc | +0.0555 | [+0.0511, +0.0600] | 1.000 |
| D1_TO_D2 | feature_selected_minus_single_lens_115 | recall_at_fpr_0p1pct | +0.0645 | [+0.0146, +0.0805] | 0.998 |
| D1_TO_D2 | feature_selected_minus_single_lens_115 | recall_at_fpr_1pct | +0.0490 | [+0.0279, +0.0735] | 1.000 |
| D1_TO_D2 | feature_selected_minus_single_lens_115 | precision_at_top_1pct | +0.0112 | [+0.0000, +0.0449] | 0.666 |
| D1_TO_D2 | reliability_weighted_minus_feature_selected | roc_auc | -0.0257 | [-0.0310, -0.0204] | 0.000 |
| D1_TO_D2 | reliability_weighted_minus_feature_selected | recall_at_fpr_0p1pct | -0.0600 | [-0.0827, +0.0020] | 0.044 |
| D1_TO_D2 | reliability_weighted_minus_feature_selected | recall_at_fpr_1pct | +0.0018 | [-0.0274, +0.0254] | 0.523 |
| D1_TO_D2 | reliability_weighted_minus_feature_selected | precision_at_top_1pct | -0.0112 | [-0.0449, +0.0000] | 0.000 |
| D1_TO_D2 | fixed_0.5_minus_feature_selected | roc_auc | -0.0342 | [-0.0396, -0.0287] | 0.000 |
| D1_TO_D2 | fixed_0.5_minus_feature_selected | recall_at_fpr_0p1pct | -0.0025 | [-0.0191, +0.0545] | 0.538 |
| D1_TO_D2 | fixed_0.5_minus_feature_selected | recall_at_fpr_1pct | +0.0115 | [-0.0144, +0.0387] | 0.797 |
| D1_TO_D2 | fixed_0.5_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | agreement_weighted_minus_feature_selected | roc_auc | -0.0494 | [-0.0558, -0.0425] | 0.000 |
| D1_TO_D2 | agreement_weighted_minus_feature_selected | recall_at_fpr_0p1pct | -0.0133 | [-0.0297, +0.0452] | 0.254 |
| D1_TO_D2 | agreement_weighted_minus_feature_selected | recall_at_fpr_1pct | -0.0112 | [-0.0416, +0.0193] | 0.274 |
| D1_TO_D2 | agreement_weighted_minus_feature_selected | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D1_TO_D2 | reliability_weighted_minus_fixed_0.5 | roc_auc | +0.0086 | [+0.0053, +0.0116] | 1.000 |
| D1_TO_D2 | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_0p1pct | -0.0575 | [-0.0931, +0.0022] | 0.030 |
| D1_TO_D2 | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_1pct | -0.0097 | [-0.0333, +0.0094] | 0.148 |
| D1_TO_D2 | reliability_weighted_minus_fixed_0.5 | precision_at_top_1pct | -0.0112 | [-0.0449, +0.0000] | 0.000 |
| D1_TO_D2 | reliability_weighted_minus_agreement_weighted | roc_auc | +0.0238 | [+0.0193, +0.0282] | 1.000 |
| D1_TO_D2 | reliability_weighted_minus_agreement_weighted | recall_at_fpr_0p1pct | -0.0468 | [-0.0758, +0.0110] | 0.047 |
| D1_TO_D2 | reliability_weighted_minus_agreement_weighted | recall_at_fpr_1pct | +0.0130 | [-0.0140, +0.0326] | 0.822 |
| D1_TO_D2 | reliability_weighted_minus_agreement_weighted | precision_at_top_1pct | -0.0112 | [-0.0449, +0.0000] | 0.000 |
| D1_TO_D2 | cnn_tta_ensemble_minus_feature_selected | roc_auc | -0.1261 | [-0.1367, -0.1154] | 0.000 |
| D1_TO_D2 | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_0p1pct | -0.0883 | [-0.1018, -0.0308] | 0.000 |
| D1_TO_D2 | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_1pct | -0.0753 | [-0.1115, -0.0393] | 0.000 |
| D1_TO_D2 | cnn_tta_ensemble_minus_feature_selected | precision_at_top_1pct | -0.1348 | [-0.2135, -0.0674] | 0.000 |
| D2_TO_D1 | feature_selected_minus_single_lens_115 | roc_auc | +0.0013 | [-0.0010, +0.0037] | 0.867 |
| D2_TO_D1 | feature_selected_minus_single_lens_115 | recall_at_fpr_0p1pct | -0.0739 | [-0.1068, +0.0216] | 0.099 |
| D2_TO_D1 | feature_selected_minus_single_lens_115 | recall_at_fpr_1pct | -0.0078 | [-0.0539, +0.0247] | 0.224 |
| D2_TO_D1 | feature_selected_minus_single_lens_115 | precision_at_top_1pct | +0.0000 | [+0.0000, +0.0000] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_feature_selected | roc_auc | -0.1167 | [-0.1253, -0.1087] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_feature_selected | recall_at_fpr_0p1pct | -0.0777 | [-0.1447, -0.0396] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_feature_selected | recall_at_fpr_1pct | -0.2566 | [-0.2940, -0.2030] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_feature_selected | precision_at_top_1pct | -0.0222 | [-0.0667, +0.0000] | 0.000 |
| D2_TO_D1 | fixed_0.5_minus_feature_selected | roc_auc | -0.1089 | [-0.1156, -0.1022] | 0.000 |
| D2_TO_D1 | fixed_0.5_minus_feature_selected | recall_at_fpr_0p1pct | -0.0614 | [-0.1162, -0.0389] | 0.000 |
| D2_TO_D1 | fixed_0.5_minus_feature_selected | recall_at_fpr_1pct | -0.2168 | [-0.2453, -0.1680] | 0.000 |
| D2_TO_D1 | fixed_0.5_minus_feature_selected | precision_at_top_1pct | -0.0111 | [-0.0333, +0.0000] | 0.000 |
| D2_TO_D1 | agreement_weighted_minus_feature_selected | roc_auc | -0.1021 | [-0.1090, -0.0958] | 0.000 |
| D2_TO_D1 | agreement_weighted_minus_feature_selected | recall_at_fpr_0p1pct | -0.0701 | [-0.1373, -0.0325] | 0.000 |
| D2_TO_D1 | agreement_weighted_minus_feature_selected | recall_at_fpr_1pct | -0.2428 | [-0.2796, -0.1952] | 0.000 |
| D2_TO_D1 | agreement_weighted_minus_feature_selected | precision_at_top_1pct | -0.0222 | [-0.0556, +0.0000] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_fixed_0.5 | roc_auc | -0.0078 | [-0.0130, -0.0027] | 0.001 |
| D2_TO_D1 | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_0p1pct | -0.0163 | [-0.0407, +0.0042] | 0.098 |
| D2_TO_D1 | reliability_weighted_minus_fixed_0.5 | recall_at_fpr_1pct | -0.0398 | [-0.0650, -0.0203] | 0.000 |
| D2_TO_D1 | reliability_weighted_minus_fixed_0.5 | precision_at_top_1pct | -0.0111 | [-0.0444, +0.0111] | 0.048 |
| D2_TO_D1 | reliability_weighted_minus_agreement_weighted | roc_auc | -0.0146 | [-0.0217, -0.0073] | 0.001 |
| D2_TO_D1 | reliability_weighted_minus_agreement_weighted | recall_at_fpr_0p1pct | -0.0076 | [-0.0180, +0.0056] | 0.146 |
| D2_TO_D1 | reliability_weighted_minus_agreement_weighted | recall_at_fpr_1pct | -0.0138 | [-0.0318, +0.0100] | 0.141 |
| D2_TO_D1 | reliability_weighted_minus_agreement_weighted | precision_at_top_1pct | +0.0000 | [-0.0336, +0.0333] | 0.323 |
| D2_TO_D1 | cnn_tta_ensemble_minus_feature_selected | roc_auc | -0.3322 | [-0.3448, -0.3201] | 0.000 |
| D2_TO_D1 | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_0p1pct | -0.0877 | [-0.1560, -0.0478] | 0.000 |
| D2_TO_D1 | cnn_tta_ensemble_minus_feature_selected | recall_at_fpr_1pct | -0.2978 | [-0.3377, -0.2464] | 0.000 |
| D2_TO_D1 | cnn_tta_ensemble_minus_feature_selected | precision_at_top_1pct | -0.0889 | [-0.1558, -0.0333] | 0.000 |

## 4. Reliability gate weights

Per-object CNN weight is `w_cnn = var_feat / (var_cnn + var_feat)`, where variances are across-seed dispersions of the blended rank scores on each object; both-zero ties get 0.5. No target labels or fitted gate parameters are used.

| Setting | Mean w_cnn | Median w_cnn | Min w_cnn | Max w_cnn | Mean var_cnn | Mean var_feat |
|---|---|---|---|---|---|---|
| MIXED | 0.249 | 0.153 | 0.000 | 1.000 | 0.00128 | 0.00017 |
| D1_TO_D2 | 0.342 | 0.248 | 0.000 | 1.000 | 0.00442 | 0.00104 |
| D2_TO_D1 | 0.361 | 0.255 | 0.000 | 1.000 | 0.00252 | 0.00052 |

## 5. Caveats

- All fusion rules and feature-combination candidates are evaluated on the same held-out target splits; these are exploratory comparisons, not a pre-registered model-selection estimate.
- Cross-seed rank dispersion is a weak, uncalibrated proxy for reliability; inverse-variance weighting can fail if seeds share correlated errors or collapse together under shift.
- The feature-ensemble selection uses only source validation, but the v4 feature family was designed after inspecting v3 retrieval failures (post-hoc/target-informed). The frozen splits are unchanged.
- No target-side feature normalization, AdaBN, CORAL/DANN, or transductive fitting is used; rank fusion is label-free at application time.
- Test splits are class-balanced (~50% lenses); precision at fixed top budgets is prevalence-independent only for the budget itself, not for thresholded precision. Official challenge schema/prevalence remain unavailable.
