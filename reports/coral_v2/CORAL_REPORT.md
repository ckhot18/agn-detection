# Phase 10: CORAL Feature-Level Domain Adaptation Report (`raw_v2`)

**Date:** 2026-12-18  
**Module:** [`src/lensed_agn/coral.py`](../../src/lensed_agn/coral.py)  
**Script:** [`scripts/run_coral_v2.py`](../../scripts/run_coral_v2.py)  
**Tests:** [`tests/test_v2_coral.py`](../../tests/test_v2_coral.py) (`28 passed` across full `pytest` suite)

---

## 1. CORAL Formulation

We implemented Sun et al. (2016) **Correlation Alignment (CORAL)** on the 56 E1 features after source-train `StandardScaler`:
$$X_{\text{aligned}} = (X_{\text{src}} - \mu_{\text{src}}) \, C_{\text{src}}^{-1/2} \, C_{\text{tgt}}^{1/2} + \mu_{\text{tgt}}$$
where $C_{\text{src}} = \text{Cov}(X_{\text{src,train}}) + \lambda I$ and $C_{\text{tgt}} = \text{Cov}(X_{\text{tgt,train,unlabeled}}) + \lambda I$ ($\lambda = 10^{-3}$). Target test data is **never** used to fit `StandardScaler`, `CoralAligner`, or model selection.

---

## 2. Results & Paired Bootstrap (`n_boot = 2,000`)

Full JSON: [`experiments/coral_v2/coral_results.json`](../../experiments/coral_v2/coral_results.json)

| Feature Set | Direction | Orig AUC (Model) | CORAL AUC (Model) | `Δ` AUC (95% CI) | Sig? | Cov Frobenius (`Before -> After`) |
|---|---|---|---|---|---|---|
| `original` | `D1_TO_D2` | 0.7017 (`hist_gb`) | 0.6916 (`logreg`) | `-0.0101` (`-0.0573, +0.0416`) | No | `24.17 -> 0.20` |
| `original` | `D2_TO_D1` | 0.6175 (`hist_gb`) | 0.5570 (`hist_gb`) | **`-0.0605`** (`-0.1144, -0.0063`) | **Yes (Degrades)** | `7733.58 -> 9.79` |
| `bg_sub_only` | `D1_TO_D2` | 0.6929 (`extra_trees`) | 0.6930 (`logreg`) | `+0.0001` (`-0.0500, +0.0507`) | No | `24.37 -> 0.01` |
| `bg_sub_only` | `D2_TO_D1` | 0.6424 (`hist_gb`) | 0.5953 (`hist_gb`) | `-0.0470` (`-0.1015, +0.0092`) | No | `7734.47 -> 10.05` |

---

## 3. Scientific Interpretation

1. **CORAL successfully aligns second-order statistics** (covariance Frobenius norm drops from `24.17 -> 0.20` in `D1_TO_D2` and `7733.58 -> 9.79` in `D2_TO_D1`).
2. **However, CORAL does NOT improve cross-pipeline lens detection:** It is neutral in `D1_TO_D2` (`-0.0101` / `+0.0001`, not significant) and **significantly degrades** `D2_TO_D1` (`-0.0605`, `95% CI: -0.1144 to -0.0063`).
3. **Why?** Unsupervised covariance alignment rotates and stretches `D2` features to match `D1`'s heavy-tailed covariance without knowing which directions correspond to lensing vs. non-lensing, distorting class-discriminative structure.
4. **Conclusion:** Feature-level linear covariance alignment is insufficient; improving cross-pipeline transfer likely requires **domain-invariant representation learning** (e.g., an augmented CNN with `arcsinh` compression) or **multi-domain training**.
