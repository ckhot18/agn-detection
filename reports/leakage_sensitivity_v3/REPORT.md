# Near-Duplicate Grouped Sensitivity Analysis

**Date:** 2026-12-24
**Script:** [`scripts/leakage_sensitivity_v3.py`](../../scripts/leakage_sensitivity_v3.py)
**Tests:** [`tests/test_leakage_sensitivity_v3.py`](../../tests/test_leakage_sensitivity_v3.py) (5 passed)
**Groups:** `reports/splits_v3/duplicate_groups.csv` (from the full near-duplicate scan)
**Artifacts:** `leakage_sensitivity_summary.csv`, `leakage_sensitivity_paired_deltas.csv`, `leakage_sensitivity_results.json`

## 1. Question

The audit found pervasive near-duplicate cutouts across unrelated object IDs
with no usable grouping threshold, so the splits stayed object-level.  How much
does that inflate the benchmark?  Instead of re-splitting, this analysis bounds
the consequence: every near-duplicate group that spans train/val/test is
removed entirely and the benchmark is re-evaluated.

## 2. Results (HistGB, `lens_115`)

| Setting | Leaking groups | Test objects removed | Frozen, full test | Frozen, cleaned test | Frozen, removed objects only | Retrained on cleaned train, cleaned test |
|---|---|---|---|---|---|---|
| MIXED | 498 | 1,942 | 0.9806 | 0.9769 | **0.9990** | 0.9773 |
| D1_TO_D2 | 269 | 65 | 0.7446 | 0.7425 | 0.8390 | 0.7361 |
| D2_TO_D1 | 58 | 1,587 | 0.8946 | 0.8845 | 0.9203 | 0.8893 |

Paired bootstrap (`retrained_clean` vs `frozen_clean`) is in
`leakage_sensitivity_paired_deltas.csv`; the two models are statistically
indistinguishable on the cleaned test sets.

## 3. Interpretation

- **The near-duplicate leakage is real but small in AUC terms**: removing all
  cross-split near-duplicate groups costs `0.0037` (`MIXED`), `0.0021`
  (`D1_TO_D2`) and `0.0101` (`D2_TO_D1`).  The headline conclusions are not
  driven by it.
- **The mechanism is visible**: the removed test objects score `0.92-0.999`
  AUC, far above the rest - the model recognises near-duplicates of training
  images almost perfectly.  They are simply a minority of the test set.
- Retraining on the cleaned data does not recover the lost AUC, so the drop is
  explained by the removed objects being easier, not by the model being
  mis-trained on the leaked data.
- Independent-field generalisation is still not claimed: this analysis bounds
  one specific failure mode (near-duplicate pairs), not field-to-field
  covariance of the simulation family.

## 4. Limitations

- Groups come from a g-band near-duplicate scan with a strict similarity
  definition; softer duplicates are not captured, so this is a lower bound on
  the leakage.
- Removing whole groups changes the test population (easier objects are
  removed), so the cleaned AUC is not directly comparable to a fresh-field AUC.
- One model family and one seed per setting.
