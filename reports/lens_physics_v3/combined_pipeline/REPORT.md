# Combined Pipeline of the Validated Positives

**Date:** 2026-12-24
**Script:** [`scripts/combined_pipeline_v3.py`](../../../scripts/combined_pipeline_v3.py)
**Tests:** [`tests/test_combined_pipeline_v3.py`](../../../tests/test_combined_pipeline_v3.py) (5 passed)
**Artifacts:** `combined_summary.csv`, `combined_paired_deltas.csv`, `combined_results.json`
**Components:** target moment matching (feature member), 3-seed dihedral-TTA CNN ensemble, rank fusion. 500 bootstrap resamples.

## 1. Question

Each component was positive somewhere in isolation: moment matching for LogReg
(+0.009/+0.020), TTA for the CNN (+0.0018 MIXED, +0.006 D1_TO_D2), fusion for
MIXED and D1_TO_D2. Do they stack?

## 2. Results (ROC-AUC)

| Rule | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| feature, plain | 0.9806 | **0.7446** | **0.8946** |
| feature, moment matched | 0.9782 | 0.6288 | 0.7546 |
| CNN, 3-seed TTA ensemble | 0.9907 | 0.6844 | 0.5691 |
| fixed 0.5, plain features | 0.9910 | 0.7438 | 0.7949 |
| fixed 0.5, moment-matched features | 0.9904 | 0.6817 | 0.7064 |
| agreement weighted, plain features | **0.9918** | 0.7347 | 0.8085 |
| agreement weighted, moment-matched features | **0.9918** | 0.6770 | 0.7024 |

Paired deltas versus the plain feature model are in
`combined_paired_deltas.csv`.

## 3. Interpretation

- **In-distribution the stack wins**: 0.9918, the best score in the project,
  from agreement-weighted fusion of the 3-seed TTA ensemble with the feature
  model.
- **Under shift nothing beats the plain feature model.** Fusion is at best
  neutral in `D1_TO_D2` (0.7438) and clearly worse in `D2_TO_D1` (0.8085),
  because the CNN member is still far below the feature member.
- **Moment matching does not carry over from LogReg to the tree model** - it
  *hurts* HistGB badly (`-0.116` / `-0.140`). The reason is mechanistic:
  HistGradientBoosting bins features at prediction time against thresholds
  learned in the original scale. A per-feature monotone re-scaling preserves
  the order *within* the target set but moves objects across bin boundaries, so
  the tree sees a different discretisation. Trees are invariant to monotone
  transforms applied during training, not to transforms applied only at
  prediction time. The earlier LogReg gain is therefore model-specific and
  must not be generalised.
- Net: the project has a good in-distribution ensemble and no transfer
  ensemble. The transfer gap remains a data/representation problem.

## 4. Limitations

- The CNN member is a 3-seed TTA ensemble; the feature member is one seed-42
  HistGB.  Multi-seed feature-member re-runs remain open/UNVERIFIED.
- Fusion weights are fixed rules, not learned on validation.
- Moment matching is transductive (uses unlabeled target features).
- The combined pipeline was not evaluated with the masked/incomplete-band model.
- The component/dependency choices were informed by target-test results and are
  exploratory, not a pre-registered selection; see
  `reports/MODEL_SELECTION_2026-12-24.md` and the dated audit
  `reports/AUDIT_INCONSISTENCIES_2026-12-24.md`.
