# Experiment & Milestone Log

---

# Entry: PHASE2-EDA-V2-001 — Master Manifest, Fixed Splits & Phase 2 EDA (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: BASE-V2-CLASSICAL-001 — E1 Feature Extraction & Classical ML Baselines (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: CNN-V2-001 — Five-Band CNN Baseline (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE6-DOMAIN-SHIFT-V2 — Pipeline Classifier & Feature-Group Diagnostics (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE7-FEATURE-ABLATION-V2 — Feature-Group Ablation (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE8-IMAGE-INTERVENTIONS-V2 — Controlled Image-Level Interventions (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE9-TRANSFORMATION-IMPACT-V2 — Transformation Impact & Paired Bootstrap (`raw_v2`)
**Date/time:** 2026-12-17 | **Status:** Completed  

# Entry: PHASE10-CORAL-V2 — CORAL Feature-Level Domain Adaptation (`raw_v2`)
**Date/time:** 2026-12-18 | **Status:** Completed  
- **Command:** `python scripts\run_coral_v2.py` (`n_boot=2000`)
- **Results:** CORAL reduces covariance Frobenius norm (`24.17->0.20` `D1_TO_D2`, `7733.58->9.79` `D2_TO_D1`), but does not improve lens detection (`D1_TO_D2` `-0.0101` ns, `D2_TO_D1` `-0.0605` sig).
- **Artifacts:** `src/lensed_agn/coral.py`, `experiments/coral_v2/coral_results.json`, `reports/coral_v2/CORAL_REPORT.md`.

## 2026-12-20 — `raw_v3` Splits (`splits_v3.json`)
- **Command:** `python -m scripts.create_splits_v3` (seed `42`, `is_complete_5band == True` -> `119,049` objects)
- **Output:** `data/interim_v3/splits_v3.json`
- **Counts:**
  - `MIXED`: `83,333` train / `17,857` val / `17,859` test
  - `D1_TO_D2`: `41,796` train (`D1`) / `8,956` val (`D1`) / `8,902` test (`D2`)
  - `D2_TO_D1`: `41,537` train (`D2`) / `8,901` val (`D2`) / `8,957` test (`D1`)
- **Tests:** `python -m pytest` — `42 passed in 211.43s`.

## 2026-12-20 — `raw_v3` Classical ML & CNN Baselines (`seed=42`)
- **E1 Features:** `python -m scripts.extract_e1_features_v3` (`524.79s`, `119,049` objects -> `data/processed_v3/e1_features_v3.parquet`)
- **Classical ML:** `python -m scripts.train_baselines_v3` (`7m37s`, `reports/baseline_v3/baseline_v3_summary.csv`)
- **CNN (`baseline`, `cnn4`, `seed=42`):** `python -m scripts.train_cnn_v3 --configs baseline cnn4 --seeds 42` (`4h58m55s`, `reports/cnn_v3/cnn_v3_summary.csv`)

## 2026-12-21 — `raw_v3` Domain-Shift Diagnostics (`run_domain_shift_v3.py`)
- **Command:** `python -m scripts.run_domain_shift_v3` (`13m15s`)
- **Exp 1 (E1 Pipeline Classifier):** `0.9600` overall, `0.9731` lens-only, `0.9661` non-lens-only
- **Exp 5 (CNN-4 Embedding Domain Classifier):** `0.9993` overall, `0.9998` lens-only, `0.9993` non-lens-only
- **Report:** `reports/domain_shift_v3/DOMAIN_SHIFT_REPORT.md`

## 2026-12-22 — `raw_v3` Physics-Informed Multi-Band Features (`lens_115`)
- **Feature extraction:** `python scripts/extract_lens_features_v3.py` -> `data/processed_v3/lens_features_v3.parquet` (`119,049` objects x `115` features); masked run for the `80,947` incomplete-band objects (`608.46s`, 16 workers) -> `data/processed_v3/lens_features_incomplete_v3.parquet`, provenance in `reports/phase12_physics_features/incomplete_feature_provenance.json` (NaN fraction `0.2176`, 0 astropy fallbacks).
- **All-object splits:** `python scripts/create_splits_all_v3.py` -> `data/interim_v3/splits_v3_all.json` (`ALL_MIXED` 139,995/29,998/30,003; `ALL_D1_TO_D2` 69,999/14,999/15,001; `ALL_D2_TO_D1` 69,996/14,999/15,002).
- **Main benchmark:** `python scripts/train_lens_models_v3.py --n-boot 1000` (`2239.1s`) -> `reports/lens_physics_v3/lens_v3_summary.csv`, `lens_v3_results.json`, `paired_bootstrap_deltas.csv`.
  - `MIXED` HistGB AUC: `e1_56` `0.9558`, `lens_115` `0.9807`, `e1_lens_171` `0.9820`, `lens_physics_core` `0.9794`; paired `lens_115 - e1_56` `+0.0248` (`+0.0227, +0.0267`).
  - `D1_TO_D2` HistGB AUC: `0.6384` / `0.7446` / `0.7172` / `0.7627`; paired `lens_115 - e1_56` `+0.1061` (`+0.0957, +0.1160`), `lens_physics_core - e1_56` `+0.1242`.
  - `D2_TO_D1` HistGB AUC: `0.6550` / `0.8946` / `0.8725` / `0.8782`; paired `lens_115 - e1_56` `+0.2396` (`+0.2288, +0.2500`).
- **All-object masked experiment:** `python scripts/train_lens_incomplete_v3.py --seeds 42 --n-boot 1000` (`520.7s`) -> `reports/lens_physics_v3/all_objects_summary.csv`, `all_objects_paired_bootstrap.csv`, `incomplete_by_n_bands.csv`, `all_objects_results.json`.
  - `ALL_MIXED`: incomplete AUC `0.9502 -> 0.9696` (`+0.0193`, `+0.0173, +0.0212`); complete `-0.0008`.
  - `ALL_D1_TO_D2`: incomplete `0.7089 -> 0.7249` (`+0.0160`, `+0.0084, +0.0228`); complete `-0.0058`.
  - `ALL_D2_TO_D1`: incomplete `0.8226 -> 0.8821` (`+0.0595`, `+0.0533, +0.0659`); complete `+0.0057`.
- **Analysis:** `python scripts/analyze_lens_v3.py --n-boot-paired 1000` (`588.8s`) -> `reports/lens_physics_v3/analysis/`. HistGB vs CNN-4 paired AUC: `MIXED` `-0.0057` (`lens_115`), `D1_TO_D2` `+0.0342` (`lens_115`) / `+0.0523` (`lens_physics_core`), `D2_TO_D1` `+0.3022` (`lens_115`).
- **Domain diagnostics:** `python scripts/run_lens_domain_v3.py --n-boot 1000` (`424.4s`). Pipeline-classifier AUC: `e1_56` `0.9598`, `lens_115` `0.9846`, `lens_physics_core` `0.9692`, `e1_lens_171` `0.9863`; lowest group `multi_band_relative` `0.7427`, `multi_peak` `0.8242`.
- **Report:** `reports/lens_physics_v3/LENS_PHYSICS_REPORT.md`.
- **Multi-seed robustness:** `python scripts/train_lens_multiseed_v3.py --seeds 42 101 202 303 404 --n-boot 1000` (`423.8s`) -> `reports/lens_physics_v3/multiseed/` (mean ± SD AUC: MIXED `lens_115` `0.9807 ± 0.0002`, `D1_TO_D2` `0.7420 ± 0.0060`, `D2_TO_D1` `0.8965 ± 0.0017`; paired `lens_115 - e1_56` positive in 5/5 seeds in every setting).
- **CNN + feature fusion:** `python scripts/ensemble_lens_cnn_v3.py --n-boot 1000` (`168.4s`) -> `reports/lens_physics_v3/ensemble/`. Average-rank blend (`w=0.5`) AUC: `MIXED` `0.9902` (`+0.0038` vs CNN, `+0.0096` vs features), `D1_TO_D2` `0.7583` (`+0.0480` / `+0.0137`), `D2_TO_D1` `0.8049` (`+0.2124` vs CNN but `-0.0897` vs features). Weight sweep: optimal `w` is `0.4` (`MIXED`), `0.6` (`D1_TO_D2`), `1.0` (`D2_TO_D1`), so no fixed weight is safe under both shift directions.
- **Calibration transfer:** `python scripts/calibrate_lens_v3.py` (`8.6s`) -> `reports/lens_physics_v3/calibration/`. Source-validation Platt/isotonic calibration fixes `MIXED` ECE (`0.0237 -> 0.0051`, slope `1.305 -> 1.004`) but not cross-pipeline: `D1_TO_D2` ECE `0.1709 -> 0.1862`, `D2_TO_D1` `0.0554 -> 0.0673` (target calibration slopes `0.43` / `0.83`).
- **Domain-robust feature selection:** `python scripts/select_robust_features_v3.py` (`231.5s`) -> `reports/lens_physics_v3/robust_selection/`. Stability `2*|AUC-0.5|*(1-KS)` computed on `MIXED` train only; top-15 includes per-band asymmetry, radial fractions, relative half-light radii, and `peak_pair_sed_corr`. Selected subsets beat 3-draw random controls under shift (`D1_TO_D2` `k=20`: `0.7493` vs `0.6906`; `D2_TO_D1` `k=10`: `0.8639` vs `0.7769`) but not the full `lens_115` (`0.7446` / `0.8946`) except marginally in `D1_TO_D2`, and are worse than random in `MIXED`.
- **AdaBN test-time adaptation:** `python scripts/adapt_cnn_v3.py --n-boot 1000` (`1239.7s`) -> `reports/lens_physics_v3/adabn/`. Re-estimating CNN BatchNorm statistics on unlabeled target images leaves `MIXED` unchanged (`0.9864 -> 0.9865`) but hurts under shift: `D1_TO_D2` `0.7103 -> 0.6331` (paired `-0.0772`, CI `-0.0834..-0.0713`) and `D2_TO_D1` `0.5925 -> 0.5778` (`-0.0147`, CI `-0.0185..-0.0106`). Adapting on source validation images is also harmful but less so in `D1_TO_D2` (`0.6779`), so target statistics are not the missing piece.

## 2026-12-23 - Documentation review fixes & official challenge context
- **README:** renamed the status heading (no longer `raw_v2`-only; `raw_v3` is the active challenge training dataset), removed AdaBN from the next-priorities list (tested and rejected), and added explicit claim boundaries: conclusions restricted to `D1`/`D2`, CNN results single-seed, official metric/test set unpublished.
- **`CURRENT_STATUS.md`:** updated next priorities (shift-aware fusion, masked SSL, TENT/FDA, multi-seed CNN), caveats, and challenge status.
- **`reports/CHALLENGE_CONTEXT.md`:** new summary of the official challenge description (data, labels, pipelines, contaminants, test set, submission, co-authorship) and the open questions (metric, prevalence, pipeline mix, incomplete-band test simsets, doubles/quads scoring).
- **Not done in this window:** multi-seed CNN retraining (needs several GPU-hours); recorded as a planned item instead.

## 2026-12-23 - `raw_v3` Controlled Background Intervention (`run_image_interventions_v3.py`)
- **Command:** `python scripts/run_image_interventions_v3.py --n-boot 1000` (`175.2s`) -> `reports/lens_physics_v3/interventions/`.
- **Design:** frozen `lens_115` HistGB; per-band outer-annulus median (`r >= 16 px`) subtracted from test images; `none` control reproduces the benchmark AUC (`MIXED` `0.9806` exactly, `D2_TO_D1` `0.8948` vs `0.8946` from HDF5/FITS round-off).
- **Results:** AUC `MIXED` `0.9806 -> 0.9750`, `D1_TO_D2` `0.7446 -> 0.7489`, `D2_TO_D1` `0.8948 -> 0.8926`; paired deltas `-0.0056` (`-0.0064, -0.0048`), `+0.0044` (`0.0032, 0.0055`), `-0.0022` (`-0.0027, -0.0017`). Significant but small: sky removal does not close the transfer gap, and the sign is direction-dependent.
