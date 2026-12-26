# Small-Scope Masked-Band Self-Supervised CNN Pilot

**Generated:** 2026-12-25 (provenance commit `2aaf42d7d21645e8a172046aa51a2e64cd11e489`)

**Scope:** exploratory one-seed pilot on complete-object HDF5 cutouts (seed 42); deterministic stratified training subset of at most 8000 objects per setting; 3 contrastive epochs then 4 supervised epochs per arm. Pretraining uses only unlabeled source-training images (no validation/test images or labels). This is not the full 199,996-object masked pretraining run.

## 1. Test retrieval metrics (single seed)

| Setting | Arm | n | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | P@top0.1% | P@top1% | R@top1% | Val AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| MIXED | scratch | 17859 | 0.9158 | 0.9133 | 0.0444 | 0.3590 | 0.9444 | 0.9553 | 0.0191 | 0.9172 |
| MIXED | pretrained | 17859 | 0.9262 | 0.9280 | 0.1458 | 0.4230 | 1.0000 | 1.0000 | 0.0200 | 0.9274 |
| D1_TO_D2 | scratch | 8902 | 0.5655 | 0.5739 | 0.0004 | 0.0427 | 0.4444 | 0.7865 | 0.0157 | 0.9684 |
| D1_TO_D2 | pretrained | 8902 | 0.5492 | 0.5507 | 0.0004 | 0.0211 | 0.2222 | 0.5955 | 0.0119 | 0.9592 |
| D2_TO_D1 | scratch | 8957 | 0.3345 | 0.4430 | 0.0076 | 0.0198 | 0.8889 | 0.7222 | 0.0145 | 0.9155 |
| D2_TO_D1 | pretrained | 8957 | 0.4176 | 0.5026 | 0.0116 | 0.0361 | 1.0000 | 0.8556 | 0.0171 | 0.9270 |

## 2. Paired bootstrap: pretrained - scratch (seed 42)

| Setting | Metric | Δ | 95% CI | frac > 0 |
|---|---|---|---|---|
| MIXED | roc_auc | +0.0104 | [+0.0083, +0.0127] | 1.000 |
| MIXED | average_precision | +0.0147 | [+0.0114, +0.0182] | 1.000 |
| MIXED | recall_at_fpr_0p1pct | +0.1014 | [+0.0255, +0.1501] | 0.999 |
| MIXED | recall_at_fpr_1pct | +0.0640 | [+0.0334, +0.0876] | 1.000 |
| MIXED | precision_at_top_1pct | +0.0447 | [+0.0168, +0.0782] | 1.000 |
| D1_TO_D2 | roc_auc | -0.0163 | [-0.0214, -0.0106] | 0.000 |
| D1_TO_D2 | average_precision | -0.0232 | [-0.0298, -0.0164] | 0.000 |
| D1_TO_D2 | recall_at_fpr_0p1pct | +0.0000 | [-0.0040, +0.0009] | 0.156 |
| D1_TO_D2 | recall_at_fpr_1pct | -0.0216 | [-0.0312, -0.0070] | 0.000 |
| D1_TO_D2 | precision_at_top_1pct | -0.1910 | [-0.2921, -0.1011] | 0.000 |
| D2_TO_D1 | roc_auc | +0.0831 | [+0.0791, +0.0871] | 1.000 |
| D2_TO_D1 | average_precision | +0.0597 | [+0.0554, +0.0633] | 1.000 |
| D2_TO_D1 | recall_at_fpr_0p1pct | +0.0040 | [+0.0020, +0.0087] | 1.000 |
| D2_TO_D1 | recall_at_fpr_1pct | +0.0163 | [+0.0089, +0.0229] | 1.000 |
| D2_TO_D1 | precision_at_top_1pct | +0.1333 | [+0.0667, +0.2111] | 1.000 |

## 3. Caveats and interpretation

- This is a feasibility pilot, not a powered comparison: one seed, a capped training subset, and a few epochs. Differences may be noise and do not estimate full-data SSL performance.
- Pretraining uses only complete-object source-training cutouts; the 80,947 raw_v3 incomplete-band objects were not included, so the full masked all-object pretraining bet remains untested.
- The InfoNCE pretext combines dihedral invariance with random band masking. It is label-free but not a reconstruction objective; the band mask may act as a simple augmentation rather than a strong masked-modeling signal.
- Test splits are complete-object balanced (~50% lenses), matching other repo reports; threshold/prevalence-dependent conclusions are not made here.
- No target-side adaptation or target labels are used; all models train on the source-training split of each setting.
