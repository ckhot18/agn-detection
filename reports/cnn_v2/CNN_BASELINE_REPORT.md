# Five-Band CNN Baseline Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/raw_v2/small_dataset` (`4,000` objects, `(5, 41, 41)` float32 cubes)  
**Modules:** [`src/lensed_agn/cnn_data.py`](../../src/lensed_agn/cnn_data.py), [`src/lensed_agn/cnn_model.py`](../../src/lensed_agn/cnn_model.py), [`scripts/train_cnn_v2.py`](../../scripts/train_cnn_v2.py)  
**Tests:** [`tests/test_v2_cnn.py`](../../tests/test_v2_cnn.py) (`21 passed` across full `pytest` suite)

---

## 1. Architecture, Data Loading & Preprocessing

- **Data Pipeline (`FiveBandFitsDataset`):** Loads all five bands in fixed order `("g", "r", "i", "z", "y")` per `object_id` into shape `(5, 41, 41)`. Non-finite pixels (NaN/Inf) are explicitly replaced with `0.0` and counted (`0` non-finite pixels observed across all splits).
- **Normalization (Train-Only):** Per-band channel standardization `(x - mean_b) / std_b` fitted strictly on each setting's training split. We avoided per-image min-max/z-score normalization so relative inter-band and inter-object intensity information is preserved.
- **Architecture (`FiveBandCNN`):**
  - 3 convolutional blocks: `Conv2d(5->32, k=3, p=1) + BN + ReLU + MaxPool(2)` -> `Conv2d(32->64, k=3, p=1) + BN + ReLU + MaxPool(2)` -> `Conv2d(64->128, k=3, p=1) + BN + ReLU + AdaptiveAvgPool2d(1)`.
  - Classification head: `Flatten -> Dropout(0.25) -> Linear(128, 32) -> ReLU -> Linear(32, 1)` (binary logit).
- **Training & Hardware:** `PyTorch 2.6.0+cu124` on `NVIDIA GeForce RTX 2050 (4 GB)`, `seed = 42`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `BCEWithLogitsLoss`, `batch_size = 64`, `max_epochs = 40`, early stopping `patience = 8` on validation ROC-AUC. Total runtime across all 3 settings: `2m 55s`.

---

## 2. Evaluation Results (`1,000`-resample stratified bootstrap 95% CIs)

Full table: [`cnn_metrics_table.csv`](cnn_metrics_table.csv) | Training curves: [`fig1_cnn_training_curves.png`](figures/fig1_cnn_training_curves.png)

| Eval Slice | `n` | ROC-AUC (95% CI) | AP | Acc @0.50 | P / R / F1 @0.50 | Val Thresh | F1 @Val |
|---|---:|---|---:|---:|---|---:|---:|
| `MIXED` | 600 | **0.867** (0.837–0.894) | 0.859 | 0.500 | 0.500 / 0.007 / 0.013 | 0.054 | **0.792** |
| `MIXED_D1` | 300 | **0.910** (0.877–0.938) | 0.923 | 0.507 | 1.000 / 0.013 / 0.026 | 0.054 | **0.808** |
| `MIXED_D2` | 300 | **0.819** (0.773–0.863) | 0.788 | 0.493 | 0.000 / 0.000 / 0.000 | 0.054 | **0.777** |
| `D1_TO_D2` | 300 | **0.634** (0.572–0.694) | 0.624 | 0.577 | 0.561 / 0.700 / 0.623 | 0.726 | 0.484 |
| `D2_TO_D1` | 300 | **0.456** (0.392–0.518) | 0.485 | 0.493 | 0.490 / 0.313 / 0.382 | 0.304 | 0.450 |

---

## 3. Comparison Against Classical Baselines

Full comparison CSV: [`cnn_vs_classical_comparison.csv`](cnn_vs_classical_comparison.csv)

| Eval Slice | Dummy | Logistic Regression | Extra Trees | HistGradientBoosting | 5-Band CNN |
|---|---:|---:|---:|---:|---:|
| `MIXED` (ROC-AUC) | 0.500 | 0.890 | 0.922 | **0.923** | 0.867 |
| `MIXED_D1` (ROC-AUC) | 0.500 | 0.935 | 0.947 | **0.950** | 0.910 |
| `MIXED_D2` (ROC-AUC) | 0.500 | 0.834 | **0.893** | 0.889 | 0.819 |
| `D1_TO_D2` (ROC-AUC) | 0.500 | **0.727** | 0.678 | 0.702 | 0.634 |
| `D2_TO_D1` (ROC-AUC) | 0.500 | **0.705** | 0.600 | 0.617 | 0.456 |

### Key Findings
1. **Does the CNN improve `MIXED` performance?** No. The modest 5-band CNN (`0.867` ROC-AUC) trails all three learned classical baselines (`0.890–0.923`).
2. **Does it perform differently on `D1` and `D2`?** Yes: like the classical models, it scores higher on `MIXED_D1` (`0.910`) than `MIXED_D2` (`0.819`).
3. **Does it generalise better across pipelines?** No. It trails `LogisticRegression` in both `D1_TO_D2` (`0.634` vs `0.727`) and `D2_TO_D1` (`0.456` vs `0.705`, where `D2_TO_D1` is at/below chance).
4. **Probability calibration note:** On `MIXED`, the CNN's raw probabilities at the best-val-AUC epoch were shifted low (`val_thresh = 0.054`), causing `0.50`-threshold F1 to collapse (`0.013`) despite `0.867` ROC-AUC.

---

## 4. Limitations & Reproducibility

- **Limitations:** Single modest architecture without data augmentation or learning-rate scheduling; sensitive to raw intensity scale differences between `D1` and `D2`.
- **Reproducibility:** Run `python scripts/train_cnn_v2.py` (uses `splits_v2.json`, `manifest_v2.parquet`, `seed = 42`).
