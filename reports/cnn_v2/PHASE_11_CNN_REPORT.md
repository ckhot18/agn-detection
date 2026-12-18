# Phase 11: Five-Band CNN Development & Cross-Domain Generalisation (`raw_v2`)

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows  
**Modules:** [`src/lensed_agn/cnn_data.py`](../../src/lensed_agn/cnn_data.py), [`src/lensed_agn/cnn_model.py`](../../src/lensed_agn/cnn_model.py), [`scripts/run_cnn_phase11.py`](../../scripts/run_cnn_phase11.py)  
**Tests:** [`tests/test_v2_cnn_phase11.py`](../../tests/test_v2_cnn_phase11.py) (`30 passed` across full `pytest` suite)

---

## 1. Screening Results (`seed = 42`)

| Experiment | Augmentation | Input | `MIXED` Test AUC | `D1_TO_D2` Test AUC | `D2_TO_D1` Test AUC |
|---|---|---|---:|---:|---:|
| `CNN-0` (Baseline) | None | Raw + Std | 0.8667 | 0.6337 | 0.4561 |
| `CNN-1` (`CompactFiveBandCNN`) | None | Raw + Std | 0.8288 | 0.6384 | **0.6357** |
| `CNN-2` (`CompactFiveBandCNN`) | Dihedral | Raw + Std | 0.9067 | 0.6396 | 0.5488 |
| `CNN-3` (`CompactFiveBandCNN`) | None | Arcsinh + Std | 0.8788 | 0.6663 | 0.5793 |
| **`CNN-4`** (`CompactFiveBandCNN`) | **Dihedral** | **Arcsinh + Std** | **0.9645** | **0.7078** | 0.4562 |

Top 2 configurations selected by mean validation ROC-AUC: **`CNN-4`** and **`CNN-2`**.

---

## 2. Multi-Seed Evaluation (`seeds = 42, 101, 202`)

| Config | `MIXED` Test AUC (mean ± std) | `D1_TO_D2` Test AUC (mean ± std) | `D2_TO_D1` Test AUC (mean ± std) |
|---|---|---|---|
| **`CNN-4` (Dihedral + Arcsinh)** | **0.9601 ± 0.0042** (`0.9645, 0.9544, 0.9614`) | **0.6930 ± 0.0145** (`0.7078, 0.6980, 0.6733`) | 0.5003 ± 0.0321 (`0.4562, 0.5315, 0.5133`) |
| `CNN-2` (Dihedral + Raw) | 0.9070 ± 0.0099 (`0.9067, 0.9192, 0.8950`) | 0.6348 ± 0.0087 (`0.6396, 0.6422, 0.6226`) | 0.5421 ± 0.0311 (`0.5488, 0.5765, 0.5011`) |

---

## 3. Frozen-Embedding Domain Classifier (`CNN-4` `MIXED`, `seed = 42`)

A `LogisticRegression` classifier trained on frozen 128-D `CNN-4` embeddings to distinguish `D1` vs `D2` achieves:
- **Overall:** `0.9870` ROC-AUC
- **Lens-only:** `0.9888` ROC-AUC
- **Non-Lens-only:** `0.9852` ROC-AUC

---

## 4. Key Scientific Conclusions & Recommendation

1. **Dihedral augmentation + `arcsinh` compression (`CNN-4`)** dramatically improves `MIXED` lens detection to **`0.9601 ± 0.0042` ROC-AUC**, outperforming both `CNN-0` (`0.8667`) and the best classical baseline (`HistGradientBoosting` `0.9226`).
2. **`D1_TO_D2` transfer** also improves (`0.6337 -> 0.6930 ± 0.0145`), approaching `LogisticRegression` (`0.7274`).
3. **However, `D2_TO_D1` remains at chance (`0.5003 ± 0.0321`)** and `CNN-4`'s frozen embeddings still encode simulation pipeline identity at **`0.9870` ROC-AUC**.
4. **Recommendation:** These results directly justify **Phase 11D (Domain-Adversarial Neural Network / DANN)** with a Gradient Reversal Layer on `CNN-4` to explicitly suppress pipeline-specific features in the 128-D representation while preserving lens morphology.
