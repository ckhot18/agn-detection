# Phase 11D: Domain-Adversarial Five-Band CNN (DANN) Report (`raw_v2`)

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), Windows  
**Module:** [`src/lensed_agn/cnn_model.py`](../../src/lensed_agn/cnn_model.py) (`GradientReversalLayer`, `DomainAdversarialFiveBandCNN`)  
**Script:** [`scripts/run_dann_v2.py`](../../scripts/run_dann_v2.py)  
**Tests:** [`tests/test_v2_dann.py`](../../tests/test_v2_dann.py) (`32 passed` across full `pytest` suite)

---

## 1. Architecture & Protocol

- **Architecture:** `CompactFiveBandCNN` encoder (`CNN-4` preprocessing: train-only `arcsinh` + channel standardization + dihedral augmentation) with two heads: `lens_head` (trained on labeled source train, `1,400` objects) and `domain_head` behind a `GradientReversalLayer` (trained on source train + **unlabeled** target train, `2,800` objects).
- **GRL Schedule:** Conservative Ganin et al. (2016) schedule $\alpha_p = \lambda_{\text{grl}} \left(\frac{2}{1 + \exp(-10 p)} - 1\right)$ with $\lambda_{\text{grl}} = 0.25$.
- **Selection:** Best checkpoint selected strictly by **source-validation lens ROC-AUC** (`patience = 10`).

---

## 2. Multi-Seed Results (`seeds = 42, 101, 202`)

Full CSV: [`experiments/dann_v2/dann_results.csv`](../../experiments/dann_v2/dann_results.csv)

| Direction | Seed | DANN Test AUC | `CNN-4` Test AUC | `Δ` vs `CNN-4` (Sig?) | Frozen-Emb Domain AUC |
|---|---:|---:|---:|---|---|
| `D1_TO_D2` | 42 | 0.7120 | 0.7078 | `+0.0042` (No) | 0.9709 |
| `D1_TO_D2` | 101 | 0.7162 | 0.6980 | `+0.0182` (No) | 0.9746 |
| `D1_TO_D2` | 202 | 0.6521 | 0.6733 | `-0.0212` (No) | 0.9811 |
| **`D1_TO_D2` Mean** | — | **0.6934 ± 0.0293** | **0.6930 ± 0.0145** | `+0.0004` | **0.9755** |
| `D2_TO_D1` | 42 | 0.6026 | 0.4562 | **`+0.1464` (Yes)** | 0.9870 |
| `D2_TO_D1` | 101 | 0.6192 | 0.5315 | **`+0.0876` (Yes)** | 0.9857 |
| `D2_TO_D1` | 202 | 0.5328 | 0.5133 | `+0.0195` (No) | 0.9889 |
| **`D2_TO_D1` Mean** | — | **0.5849 ± 0.0374** | **0.5003 ± 0.0321** | **`+0.0845`** | **0.9872** |

---

## 3. Scientific Interpretation

1. **DANN significantly rescues `D2_TO_D1` transfer in 2 of 3 seeds** (`+0.1464` at `seed=42`, `+0.0876` at `seed=101`; mean `0.5849` vs `CNN-4`'s `0.5003` chance level), while **preserving `D1_TO_D2`** (`0.6934` vs `0.6930`).
2. **However, `DANN` still trails `LogisticRegression` on E1 features** (`0.7274` `D1_TO_D2`, `0.7049` `D2_TO_D1`) and `CNN-4`+DANN embeddings remain `97.5%–98.7%` domain-separable under $\lambda_{\text{grl}} = 0.25$.
3. **Overall Research Conclusion:** Across all 11 phases, `CNN-4` excels on `MIXED` (`0.9601` AUC), while classical `LogisticRegression` on E1 features remains the strongest, most consistent cross-pipeline baseline (`0.7274` `D1_TO_D2`, `0.7049` `D2_TO_D1`).
