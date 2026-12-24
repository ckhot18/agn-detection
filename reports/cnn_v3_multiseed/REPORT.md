# Multi-Seed CNN Evaluation

**Date:** 2026-12-23 (TTA status updated 2026-12-24)
**Training:** [`scripts/train_cnn_v3.py`](../../scripts/train_cnn_v3.py) (`cnn4`, seeds 42/101/202, 4 data-loader workers, RTX 2050 4 GB)
**Aggregation:** [`scripts/aggregate_cnn_multiseed_v3.py`](../../scripts/aggregate_cnn_multiseed_v3.py)
**Tests:** [`tests/test_aggregate_cnn_multiseed_v3.py`](../../tests/test_aggregate_cnn_multiseed_v3.py) (6 passed)
**Artifacts:** `multiseed_cnn_summary.csv`, `multiseed_cnn_per_seed.csv`, `multiseed_cnn_ensemble_deltas.csv`, `multiseed_cnn_results.json`

## 1. Question

All earlier CNN numbers were a single seed (42). How stable are they, and does
averaging seeds help? This closes the "CNN results are single-seed" caveat for
the plain CNN.

## 2. Results (ROC-AUC, 3 seeds)

| Setting | Seed 42 | Seed 101 | Seed 202 | Mean ± SD | Ensemble |
|---|---|---|---|---|---|
| MIXED | 0.9864 | 0.9885 | 0.9887 | **0.9879 ± 0.0013** | **0.9901** |
| D1_TO_D2 | 0.7103 | 0.6649 | 0.6224 | **0.6659 ± 0.0440** | 0.6815 |
| D2_TO_D1 | 0.5925 | 0.5396 | 0.5664 | **0.5661 ± 0.0264** | 0.5691 |

Ensemble versus the best individual seed (paired bootstrap, 1000 resamples):

| Setting | ΔAUC | 95% CI |
|---|---|---|
| MIXED | **+0.0014** | +0.0010..+0.0018 |
| D1_TO_D2 | **−0.0288** | −0.0319..−0.0257 |
| D2_TO_D1 | **−0.0234** | −0.0262..−0.0206 |

## 3. Interpretation

- **In-distribution the CNN is stable and strong** (`0.9879 ± 0.0013`), and the
  seed ensemble adds a small significant gain (`0.9901`). The "CNN is best
  in-distribution" claim survives multi-seed evaluation.
- **Under pipeline shift the single seed was optimistic.** `D1_TO_D2` falls
  from `0.7103` (seed 42) to `0.6659 ± 0.0440`; `D2_TO_D1` from `0.5925` to
  `0.5661 ± 0.0264`. The seed spread (`0.044`) is larger than any mitigation
  effect measured for the CNN.
- **The seed ensemble is not a transfer fix.** It is significantly worse than
  the luckiest seed in both transfer directions, because averaging cannot
  create signal that no seed has.
- The feature model remains far ahead under shift (`0.7446` / `0.8946`), so the
  model-family conclusion is unchanged and now better supported.

These numbers supersede the single-seed CNN reference in the README and the
evidence synthesis.  Paired feature-vs-CNN deltas recomputed against saved
predictions (seed-42 feature predictions vs seed-42 CNN, plain 3-seed mean, and
3-seed TTA ensemble) are in
`reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv` and summarised
in [`../EVIDENCE_SYNTHESIS.md`](../EVIDENCE_SYNTHESIS.md) RQ9.

## 4. Limitations

- Three seeds (the lower end of the requested 3-5); the SD is estimated from
  two degrees of freedom.
- The seed ensemble is a simple probability average; no calibration is applied.
- TTA was originally evaluated for seed 42 only; it has since been evaluated for
  all three seeds (seeds 42/101/202; `reports/lens_physics_v3/cnn_tta/REPORT.md`)
  and the 3-seed TTA ensemble is used in the combined pipeline
  (`reports/lens_physics_v3/combined_pipeline/REPORT.md`).  Fixed-weight and
  shift-aware fusion, operational evaluation, style decomposition, and the
  combined-pipeline feature member remain seed-42-only re-runs (UNVERIFIED for
  multi-seed CNN).
- Training used a CUDA build (`torch 2.14.1+cu130`) on an RTX 2050; the exact
  wall-clock per run is in the training report.
