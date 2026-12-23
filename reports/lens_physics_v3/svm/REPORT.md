# SVM Baselines on Physics-Informed Features

**Date:** 2026-12-24
**Script:** [`scripts/train_lens_svm_v3.py`](../../../scripts/train_lens_svm_v3.py)
**Tests:** [`tests/test_train_lens_svm_v3.py`](../../../tests/test_train_lens_svm_v3.py) (8 passed)
**Artifacts:** `svm_summary.csv`, `svm_paired_deltas.csv`, `svm_results.json`, `predictions/{setting}/`
**Protocol:** frozen `splits_v3.json`, `lens_115`; 500 bootstrap resamples.

## 1. Setup

- `linear_svm`: StandardScaler + LinearSVC(C=1) on the full training split.
- `rbf_svm`: StandardScaler + SVC(RBF, gamma="scale") on a 12,000-object
  stratified subsample (exact kernel methods do not scale to 80k objects here).
- Decision scores are Platt-scaled with a logistic fit on the training scores
  (monotone, so AUC is unchanged; Brier/log-loss become interpretable).
- Reference: the frozen `lens_115` HistGB saved predictions.

## 2. Results (ROC-AUC / AP / recall@1% FPR)

| Setting | Linear SVM | RBF SVM | HistGB reference |
|---|---|---|---|
| MIXED | 0.9323 / 0.9341 / 0.4410 | 0.9688 / 0.9694 / 0.6413 | **0.9806** / 0.9813 / 0.7351 |
| D1_TO_D2 | 0.5826 / 0.6076 / 0.0540 | 0.7139 / 0.7222 / 0.1157 | **0.7446** / 0.7467 / 0.1320 |
| D2_TO_D1 | 0.7636 / 0.7886 / 0.1000 | 0.8580 / 0.8680 / 0.2207 | **0.8946** / 0.9010 / 0.2934 |

Paired deltas versus HistGB are all significantly negative (95% CI excludes
zero in every cell; `svm_paired_deltas.csv`): RBF `-0.0119` / `-0.0306` /
`-0.0367`, linear `-0.0483` / `-0.1620` / `-0.1311`.

## 3. Interpretation

- **No SVM beats the boosted-tree reference**, in-distribution or under shift.
- The **kernel matters far more than the loss**: RBF recovers most of the
  cross-pipeline performance with only 12k training objects, while the linear
  SVM collapses under shift (`0.58` in `D1_TO_D2`). This is consistent with the
  project's earlier finding that the lens signal is not a simple linear
  direction in this feature space.
- The RBF SVM is the second-best transfer model measured so far. It does not
  change the model recommendation (HistGB), but it is a useful diversity
  member for an ensemble.

## 4. Limitations

- The RBF SVM sees 12k of 83k training objects; with the full set its
  in-distribution score would likely rise.
- Hyperparameters were not tuned (`C=1`, `gamma="scale"`), so this is a
  baseline, not an SVM ceiling.
- Platt scaling is fitted on training scores, so its probabilities are
  optimistic; only rank metrics are interpreted.
