# Shift-Aware (Agreement-Weighted) Fusion

**Date:** 2026-12-23 (update note added 2026-12-24)
**Script:** [`scripts/shift_aware_fusion_v3.py`](../../../scripts/shift_aware_fusion_v3.py)
**Tests:** [`tests/test_shift_aware_fusion_v3.py`](../../../tests/test_shift_aware_fusion_v3.py) (11 passed)
**Artifacts:** `fusion_summary.csv`, `fusion_paired_deltas.csv`, `fusion_results.json`
**Inputs:** saved `lens_115` HistGB and CNN-4 test predictions; 500 bootstrap resamples.

## 1. Question

Fixed equal-weight rank fusion was unsafe because the CNN collapses on one
target pipeline.  Can a label-free rule recover most of the fusion gain without
that failure?  Rule: per object, `w_cnn = 1 - |rank_cnn - rank_feature|`, so the
CNN keeps its say only where the members agree.

## 2. Results (ROC-AUC)

| Rule | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| feature only | 0.9806 | 0.7446 | **0.8946** |
| CNN only | **0.9864** | 0.7103 | 0.5925 |
| fixed 0.5 | **0.9902** | 0.7583 | 0.8049 |
| fixed 0.6 | 0.9895 | **0.7607** | 0.8426 |
| agreement weighted | 0.9893 | 0.7501 | 0.8142 |

Agreement weighting beats fixed 0.5 in the worst direction (`D2_TO_D1`
`0.8049 -> 0.8142`) but stays far below the feature model alone (`0.8946`).
Paired deltas versus feature-only are in `fusion_paired_deltas.csv`.

## 3. Interpretation

Agreement is a weak proxy for reliability: in `D2_TO_D1` the CNN is near chance
yet often agrees with the feature model (both can rank easy objects correctly),
so agreement does not identify where the CNN is wrong.  The result reinforces
the earlier conclusion that fusion is only safe when both members are
informative, and that a rule based on member agreement is not a substitute for
a rule based on measured member reliability.

## 4. Limitations

- Only one agreement mapping was tested; it has no fitted parameter, which
  avoids target-label tuning but also limits its flexibility.
- Rank fusion discards calibration information.
- Single CNN seed (42) and seed-42 feature model; this is not a multi-seed
  re-run.
- **Update 2026-12-24:** the combined pipeline later evaluated the same
  agreement rule with a 3-seed TTA CNN ensemble and seed-42 feature model:
  `0.9918 / 0.7347 / 0.8085`, still below feature-only under shift
  (`0.7446 / 0.8946`).  This rule was designed and tested after fixed-weight
  fusion failed on target test; see the post-hoc disclosure in
  `reports/MODEL_SELECTION_2026-12-24.md`.
