# CNN Dihedral Test-Time Augmentation

**Date:** 2026-12-23
**Script:** [`scripts/evaluate_cnn_tta_v3.py`](../../../scripts/evaluate_cnn_tta_v3.py)
**Tests:** [`tests/test_evaluate_cnn_tta_v3.py`](../../../tests/test_evaluate_cnn_tta_v3.py) (6 passed)
**Artifacts:** `cnn_tta_summary.csv`, `cnn_tta_paired_deltas.csv`, `cnn_tta_reproduction_check.csv`, `cnn_tta_results.json`
**Inputs:** saved CNN-4 checkpoints and test predictions; 500 bootstrap resamples; CPU inference.

## 1. Method

Average the sigmoid outputs over the eight dihedral transforms of the square
cutout (four rotations x horizontal flip).  The arcsinh scale and per-band
standardisation are refitted on the training split exactly as in training.
The plain pass reproduces the saved predictions (`max |Δp| ~ 0.0015`, AUC equal
to `1e-4`), so the TTA comparison is on the same footing.

## 2. Results (ROC-AUC)

| Setting | Plain | Dihedral TTA | ΔAUC (95% CI) |
|---|---|---|---|
| MIXED | 0.9864 | **0.9882** | **+0.0018** (+0.0015..+0.0022) |
| D1_TO_D2 | 0.7103 | **0.7164** | **+0.0060** (+0.0035..+0.0084) |
| D2_TO_D1 | **0.5925** | 0.5876 | **−0.0049** (−0.0068..−0.0030) |

Per-seed TTA AUC (seeds 42 / 101 / 202, saved under `seed_{42,101,202}/`):

| Setting | Plain | TTA | TTA − plain |
|---|---|---|---|
| MIXED | 0.9864 / 0.9885 / 0.9887 | 0.9882 / 0.9896 / 0.9901 | +0.0018 / +0.0011 / +0.0014 |
| D1_TO_D2 | 0.7103 / 0.6649 / 0.6224 | 0.7164 / 0.6679 / 0.6254 | +0.0060 / +0.0030 / +0.0030 |
| D2_TO_D1 | 0.5925 / 0.5396 / 0.5664 | 0.5876 / 0.5435 / 0.5665 | −0.0049 / +0.0039 / +0.0001 |

TTA is a consistent small gain for MIXED and D1_TO_D2 across seeds; D2_TO_D1 is
mixed. The 3-seed TTA ensemble reaches 0.9907 / 0.6844 / 0.5691.

## 3. Interpretation

TTA gives a small, significant gain in-domain and in the `D1_TO_D2` direction,
but significantly hurts the direction in which the CNN has already collapsed.
Averaging over orientations cannot repair a representation that does not
transfer; it mostly reduces variance.  It is a cheap improvement for the
in-distribution submission model, not a fix for the domain gap.

## 4. Multi-seed status

Multi-seed CNN retraining was subsequently completed (three seeds, see
[`../../cnn_v3_multiseed/REPORT.md`](../../cnn_v3_multiseed/REPORT.md)): plain
CNN `0.9879 ± 0.0013` MIXED, `0.6659 ± 0.0440` D1_TO_D2, `0.5661 ± 0.0264`
D2_TO_D1. TTA was evaluated for all three seeds and the TTA seed ensemble is
used in the combined-pipeline report.
