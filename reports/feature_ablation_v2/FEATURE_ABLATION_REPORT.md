# Phase 7: Feature-Group Ablation Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/processed_v2/e1_features_v2.parquet` (`4,000` objects, `56` E1 features)  
**Splits:** `data/interim_v2/splits_v2.json` (`MIXED`: `2800/600/600`, `D1_TO_D2`: `1400/300/300`, `D2_TO_D1`: `1400/300/300`)  
**Script:** [`scripts/run_feature_ablation_v2.py`](../../scripts/run_feature_ablation_v2.py)  
**Tests:** [`tests/test_v2_feature_ablation.py`](../../tests/test_v2_feature_ablation.py) (`25 passed` across full `pytest` suite)

---

## 1. Methodology & Baseline Reproduction

We evaluated **9 feature configurations** (full 56, 4 leave-one-group-out, 4 group-only) using `LogisticRegression`, `ExtraTreesClassifier`, and `HistGradientBoostingClassifier` (`seed = 42`), selecting the best model per `(setting, configuration)` strictly by **validation ROC-AUC**.

The reproduced `all_features` baseline matches `BASELINE_REPORT.md` identically:
- `MIXED`: `HistGradientBoosting` (`0.9226` ROC-AUC, `95% CI: 0.9006–0.9401`, AP `0.9217`)
- `D1_TO_D2`: `HistGradientBoosting` (`0.7017` ROC-AUC, `95% CI: 0.6419–0.7566`, AP `0.6859`)
- `D2_TO_D1`: `HistGradientBoosting` (`0.6175` ROC-AUC, `95% CI: 0.5536–0.6762`, AP `0.6252`)

---

## 2. Ablation Comparison Table (Validation-Selected Best Model)

Full tables: [`ablation_best_per_setting.csv`](../../experiments/feature_ablation_v2/ablation_best_per_setting.csv), [`ablation_all_models.csv`](../../experiments/feature_ablation_v2/ablation_all_models.csv)  
Plot: [`fig1_ablation_roc_auc_comparison.png`](../../experiments/feature_ablation_v2/plots/fig1_ablation_roc_auc_comparison.png)

| Feature Configuration (`n`) | `MIXED` AUC (`Δ`) | `D1_TO_D2` AUC (`Δ`) | `D2_TO_D1` AUC (`Δ`) |
|---|---:|---:|---:|
| `all_features` (56) | 0.9226 (`0.0000`) | **0.7017** (`0.0000`) | 0.6175 (`0.0000`) |
| `without_background_noise` (46) | 0.9145 (`-0.0081`) | 0.6337 (`-0.0680`) | 0.6318 (`+0.0143`) |
| `without_brightness_intensity` (33) | 0.9211 (`-0.0015`) | 0.6643 (`-0.0374`) | 0.6064 (`-0.0110`) |
| `without_shape_morphology` (46) | 0.9181 (`-0.0045`) | 0.6940 (`-0.0077`) | 0.6480 (`+0.0306`) |
| `without_spatial_peaks` (43) | **0.9251** (`+0.0024`) | 0.6779 (`-0.0239`) | 0.6624 (`+0.0449`) |
| `only_background_noise` (10) | 0.8047 (`-0.1179`) | 0.6142 (`-0.0876`) | **0.7109** (`+0.0935`) |
| `only_brightness_intensity` (23) | 0.8846 (`-0.0380`) | 0.6439 (`-0.0579`) | 0.6434 (`+0.0259`) |
| `only_shape_morphology` (10) | 0.8119 (`-0.1107`) | 0.5695 (`-0.1322`) | 0.5003 (`-0.1172`) |
| `only_spatial_peaks` (13) | 0.8089 (`-0.1138`) | 0.6209 (`-0.0808`) | 0.5820 (`-0.0354`) |

---

## 3. Key Scientific Findings

1. **Removing `background_noise` does NOT symmetrically improve transfer:**
   - In `D1_TO_D2`, removing `background_noise` **hurts** transfer (`0.7017 -> 0.6337`, `Δ = -0.0680`).
   - In `D2_TO_D1`, removing `background_noise` slightly helps (`0.6175 -> 0.6318`, `Δ = +0.0143`), yet `only_background_noise` (`ExtraTrees`) achieves the highest `D2_TO_D1` score (`0.7109`). This demonstrates that `background_noise` is **not** purely a nuisance group—it carries real signal (e.g., central source flux/sky-level correlation) alongside pipeline shift.
2. **`brightness_intensity` is the strongest single group for `MIXED` (`0.8846`) and transfers consistently (`0.6439` `D1_TO_D2`, `0.6434` `D2_TO_D1`).**
3. **`shape_morphology` alone fails to transfer in `D2_TO_D1` (`0.5003`, chance level)** despite `0.8119` on `MIXED`, and removing it improves `D2_TO_D1` (`+0.0306`).
4. **Asymmetry is the rule:** `D1_TO_D2` is best with `all_features` (`0.7017`), whereas `D2_TO_D1` improves when removing `spatial_peaks` (`+0.0449`), `shape_morphology` (`+0.0306`), or `background_noise` (`+0.0143`).

---

## 4. Recommended Next Experiment (Phase 8)

Run **controlled image-level interventions** (e.g., per-image background subtraction and noise/intensity matching) on `raw_v2` to test whether normalizing image-level intensity/background scales before feature extraction or CNN training closes the `D1 <-> D2` transfer gap.
