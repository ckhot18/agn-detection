# Domain-Shift Diagnostics Report: `raw_v3`

**Date:** 2026-12-21  
**Script:** [`scripts/run_domain_shift_v3.py`](../../scripts/run_domain_shift_v3.py)  
**Machine-Readable Results:** [`domain_shift_v3_results.json`](domain_shift_v3_results.json)

---

## 1. Executive Summary & Answers to Key Questions

1. **Does severe pipeline-domain separability persist in `raw_v3`?**  
   **Yes.** A linear E1 pipeline classifier (`StandardScaler + LogisticRegression`) achieves **0.9600 ROC-AUC** (`0.9651` AP) on held-out `MIXED` test objects (`n = 17,859`).
2. **Does it exist within both lens and non-lens populations?**  
   **Yes.** Separability is even higher within each class: **0.9731 ROC-AUC** (lens-only) and **0.9661 ROC-AUC** (non-lens-only).
3. **Which image characteristics distinguish the domains most strongly?**  
   Uncalibrated pixel-level `background_noise` and `brightness_intensity` / `spatial_peaks` features show the largest KS statistics and Wasserstein distances between `D1` and `D2` (see [`feature_distributions_d1_vs_d2.csv`](feature_distributions_d1_vs_d2.csv) and [`top10_domain_ks.png`](top10_domain_ks.png)).
4. **Are the most domain-sensitive features also important for lens detection?**  
   Permutation importance on held-out test sets ([`lens_detector_importance.csv`](lens_detector_importance.csv) vs [`domain_permutation_importance.csv`](domain_permutation_importance.csv)) shows partial overlap: some intensity/background features used by `MIXED` detectors also separate `D1` from `D2`, which is consistent with the `~0.27–0.39` AUC drop under cross-pipeline transfer.
5. **Does CNN-4 learn a more domain-invariant representation at full scale?**  
   **No.** Frozen `CNN-4` (`MIXED`, `seed=42`) embeddings are **nearly 100% linearly separable** by pipeline: **0.9993 ROC-AUC** overall, **0.9998** lens-only, **0.9993** non-lens-only (even higher than `raw_v2` `CNN-4`'s `0.9870`).
6. **Strongest evidence-backed research direction for the next phase:**  
   Test controlled domain-alignment / invariance interventions (e.g., background/noise normalization or DANN on `CNN-4` at `raw_v3` scale) evaluated strictly on `D1_TO_D2` and `D2_TO_D1` while monitoring `MIXED` trade-offs.

---

## 2. Generated Artifacts

- [`domain_shift_v3_results.json`](domain_shift_v3_results.json) — Exp 1 & Exp 5 metrics with 95% CIs
- [`feature_distributions_d1_vs_d2.csv`](feature_distributions_d1_vs_d2.csv) — All 56 E1 features: Cohen's $d$, KS, BH-FDR, Wasserstein
- [`domain_permutation_importance.csv`](domain_permutation_importance.csv) — Exp 3 domain-classifier permutation importance
- [`lens_detector_importance.csv`](lens_detector_importance.csv) — Exp 4 lens-detector permutation importance
- [`error_analysis.csv`](error_analysis.csv) — Exp 6 FP/FN breakdown across `D1`/`D2`, `MIXED`/`D1_TO_D2`/`D2_TO_D1`, ML vs `CNN-4`
- [`top10_domain_ks.png`](top10_domain_ks.png) — Top 10 domain-shifted E1 features
