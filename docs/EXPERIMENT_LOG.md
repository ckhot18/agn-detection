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
- **Artifacts:** `src/lensed_agn/coral.py`, `archive/experiments/coral_v2/coral_results.json`, `archive/reports/coral_v2/CORAL_REPORT.md`.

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
- **README:** renamed the status heading (no longer `raw_v2`-only; `raw_v3` is the active challenge training dataset), removed AdaBN from the next-priorities list (tested and rejected), and added explicit claim boundaries: conclusions restricted to `D1`/`D2`, CNN results single-seed, official metric/test set unpublished. (The CNN single-seed caveat was later superseded by the 3-seed evaluation; see 2026-12-23/24 entries.)
- **`CURRENT_STATUS.md`:** updated next priorities (shift-aware fusion, masked SSL, TENT/FDA, multi-seed CNN), caveats, and challenge status.
- **`reports/CHALLENGE_CONTEXT.md`:** new summary of the official challenge description (data, labels, pipelines, contaminants, test set, submission, co-authorship) and the open questions (metric, prevalence, pipeline mix, incomplete-band test simsets, doubles/quads scoring).
- **Not done in this window:** multi-seed CNN retraining (needs several GPU-hours); recorded as a planned item instead.

## 2026-12-23 - `raw_v3` Controlled Image Interventions (`run_image_interventions_v3.py`)
- **Command:** `python scripts/run_image_interventions_v3.py --n-boot 1000` (`1289.1s`) -> `reports/lens_physics_v3/interventions/`.
- **Design:** frozen `lens_115` HistGB; one image property changed at a time on the test images (control `none`, outer-annulus background subtraction, background + noise normalisation, Gaussian blur σ=1 px, brightness ×0.5, upward noise matching to the per-band median noise of the complete sample). `none` reproduces the benchmark (`MIXED` `0.9806` exactly; `D2_TO_D1` `0.8948` vs `0.8946` from HDF5/FITS round-off).
- **AUC by arm (MIXED / D1_TO_D2 / D2_TO_D1):** none `0.9806`/`0.7446`/`0.8948`; background subtracted `0.9750`/`0.7489`/`0.8926`; background+noise normalised `0.8966`/`0.7038`/`0.8269`; blurred `0.9718`/`0.7527`/`0.8693`; brightness ×0.5 `0.9742`/`0.7094`/`0.8985`; noise matched `0.9802`/`0.7419`/`0.8946`.
- **Paired delta notes:** background+noise normalisation is the most harmful (`-0.084`/`-0.041`/`-0.068`; it also rescales flux, a stated confound); blur helps `D1_TO_D2` (`+0.008`) but hurts `D2_TO_D1` (`-0.026`); brightness scaling is direction-dependent; noise matching is ~neutral (`D2_TO_D1` CI crosses zero). No single-property intervention closes the transfer gap.

## 2026-12-23 - Priority 1: Definitive Results & Protocol Audit
- **New scripts:** `scripts/assemble_definitive_results_v3.py` (with tests), plus per-arm bootstrap CIs now saved by `ensemble_lens_cnn_v3.py`.
- **Definitive table:** `reports/lens_physics_v3/definitive/DEFINITIVE_RESULTS.md` (+ `definitive_results.csv`). Feature models: five-seed mean ± SD and 95% t-interval; CNN and fusion: seed-42 AUC with stratified bootstrap CI. E.g. `MIXED`: physics full `0.9807 ± 0.0002` (0.9804-0.9810), E1+physics `0.9820 ± 0.0001`, CNN `0.9864` (0.9851-0.9876), fusion `0.9902` (0.9893-0.9912); `D1_TO_D2`: physics core `0.7620 ± 0.0021`; `D2_TO_D1`: physics full `0.8965 ± 0.0017`.
- **Protocol audit:** `reports/lens_physics_v3/PROTOCOL_AUDIT.md` - zero train/val/test overlap in every setting, class balance 0.4996-0.5016, object-level splits preserved, and a step-by-step table of what is fit where (nothing uses held-out target labels; the fusion weight sweep is explicitly a diagnostic only).
- **Fusion explanation:** member-score Spearman ρ = 0.907 (`MIXED`), 0.544 (`D1_TO_D2`), 0.285 (`D2_TO_D1`). Fusion needs both members informative *and* complementary; in `D2_TO_D1` the CNN is near chance (0.5925), so its diversity is noise. Best worst-case fixed weight across shift directions: `w=0.6` (0.7607).

## 2026-12-23 - Priority 2: Per-Feature Evidence (`feature_evidence_v3.py`)
- **Command:** `python scripts/feature_evidence_v3.py` (`165.9s`) -> `reports/lens_physics_v3/feature_evidence/` (CSV, ECDF plots, report).
- **Question 1 (discrimination):** univariate AUC on `MIXED` test and within D1/D2; `peak_pair_sed_corr` `0.727`, `peak_count` `0.698`, `r_radial_frac_2` `0.712`.
- **Question 2 (distribution change):** KS from the domain diagnostics; `y_background` is the most separated single feature (KS `0.658`).
- **Question 3 (both directions):** direction from source train, directed AUC on target test. Group medians of the minimum transfer: multi_peak `0.597`, shape `0.523`, brightness `0.510`, background/noise `0.508`, relative band ratios `0.349`. 33/115 features are below chance on at least one target; 32/115 flip direction between D1 and D2 (22 shape, 4/4 relative ratios).
- **Question 4 (seed stability):** permutation importance across seeds 42/101/202 has pairwise Spearman `0.947`/`0.943`/`0.941`.
- **Interpretation:** achromatic multi-peak geometry/SED consistency and asymmetry transfer; relative band ratios and centroid offsets are important in-distribution but simulation-dependent; KS alone does not predict transfer loss (correlation `0.25`).

## 2026-12-23 - Priority 4: Operational Evaluation (`operational_evaluation_v3.py`)
- **Command:** `python scripts/operational_evaluation_v3.py` (`3.0s`) -> `reports/lens_physics_v3/operational/` (prevalence table, threshold table, PR plots, report).
- **Threshold degradation:** at the source-selected threshold, target FPR is `0.475` (`D1_TO_D2`, `lens_115`) and `0.234` (`D2_TO_D1`), versus `0.076` in `MIXED`.
- **Precision at 5% prevalence:** source-threshold precision `0.392` (`MIXED` fusion `0.489`), `0.082` (`D1_TO_D2`), `0.162` (`D2_TO_D1`); i.e. 2-12 candidates per true lens.
- **Label-free top-1% mode:** purity remains high even cross-pipeline (fusion `1.000` in both directions at 5% and 1% prevalence; `lens_115` `1.000` in `D2_TO_D1`, `0.605` in `D1_TO_D2` at 5%) at the cost of only ~2% recall.  High-purity low-recall candidate selection is feasible; high-recall stable-threshold detection is not.

## 2026-12-23 - Priority 5: External Validation Status
- **Document:** `reports/lens_physics_v3/EXTERNAL_VALIDATION.md`. Available: frozen held-out splits, cross-pipeline transfer, five seeds, masked-object population. Not available: official challenge test set (not released), a third simulator, real observational data. Conclusions remain restricted to D1/D2; nothing was claimed beyond that.

## 2026-12-23 - Priority 3 addendum: Band-Wise Feature Ablation (`band_ablation_v3.py`)
- **Command:** `python scripts/band_ablation_v3.py` (`130.0s`) -> `reports/lens_physics_v3/band_ablation/` (+ tests).
- **Design:** leave one band's 19 per-band features out; stack-level ratios and multi-peak features stay in every run.
- **Results (MIXED / D1_TO_D2 / D2_TO_D1):** full `0.9806`/`0.7446`/`0.8946`; without g `0.9779`/`0.7419`/`0.8967`; without r `0.9801`/`0.7307`/`0.8922`; without i `0.9801`/`0.7544`/`0.8985`; without z `0.9806`/`0.7520`/`0.8957`; without y `0.9800`/`0.7520`/`0.8943`. No band is indispensable; `r` is the most consistently useful and dropping `i` slightly improves both transfer directions.

## 2026-12-23 - Physics vs. Simulator Fingerprint (physics_vs_fingerprint_v3.py)
- **Command:** python scripts/physics_vs_fingerprint_v3.py (23.3s) -> `reports/physics_vs_fingerprint/` (+ `src/lensed_agn/fingerprint.py`, 14 tests). Style score `P(D2 | x)` from the 115 features on MIXED train; evaluated on saved HistGB and CNN-4 test predictions.
- **Method:** within-style lens AUC (10 bins), overlap-matched target AUC (target reweighted to the source training style), style-only lens AUC (1-D model fitted on MIXED validation), and an explained fraction.
- **Results (overall / within-style / matched):** feature model MIXED `0.9806`/`0.9754`/`0.9503`, D1_TO_D2 `0.7446`/`0.7448`/`0.7674`, D2_TO_D1 `0.8946`/`0.8938`/`0.8853`; CNN-4 MIXED `0.9864`/`0.9848`/`0.9701`, D1_TO_D2 `0.7103`/`0.7172`/`0.7054`, D2_TO_D1 `0.5925`/`0.5957`/`0.6117`. Style-only lens AUC is `0.475-0.489` (chance) in every setting. (Seed-42 saved predictions; not re-run across CNN seeds.)
- **Interpretation:** the simple "models rank by the global simulator style axis" hypothesis is **not supported** - conditioning on style barely changes lens AUC and style alone cannot predict the label. But transfer failure is real (CNN at chance in D2_TO_D1), and the per-feature evidence (32/115 direction reversals) shows the pipeline-dependent information is local and feature-specific rather than a single global direction.

## 2026-12-23 - Matched-PSF Intervention (un_psf_matching_v3.py)
- **Command:** python scripts/run_psf_matching_v3.py --n-boot 500 (127.8s) -> `reports/lens_physics_v3/psf_matching/` (+ 9 tests).
- **PSF estimates (sigma px, D1/D2):** `g` 3.00/3.51, `r` 2.98/3.52, `i` 3.01/3.53, `z` 3.18/3.58, `y` 3.38/3.61 - D2 is broader in every band, so only D1 can be blurred to match (no deconvolution).
- **Results:** MIXED D1 `0.9948 -> 0.9511` (paired `-0.0437`, CI `-0.0475..-0.0399`); D2_TO_D1 target D1 `0.8948 -> 0.7038` (paired `-0.1911`, CI `-0.2018..-0.1818`). Pipeline-probe AUC is unchanged by the matching (`0.9845 -> 0.9869`).
- **Interpretation:** PSF difference is real but is **not** the fingerprint axis, and matching it destroys lens morphology. Another negative result for single-property explanations.

## 2026-12-23 - Morphology Interventions (un_morphology_interventions_v3.py)
- **Command:** python scripts/run_morphology_interventions_v3.py --n-boot 500 --max-objects 4000 (208.1s) -> `reports/lens_physics_v3/morphology_interventions/` (+ 10 tests). Arms: rot90, second-image flux x0.25/x2, peak-separation warp x0.75/x1.25.
- **Results (MIXED / D1_TO_D2 / D2_TO_D1, AUC):** none `0.9814`/`0.7457`/`0.8974`; rot90 `-0.0002`/`+0.0008`/`-0.0003` (ns in every setting); peak2 x0.25 `-0.0118`/`+0.0071`/`-0.0127`; peak2 x2 `-0.0018`/`-0.0228`/`-0.0049`; separation x0.75 `-0.0833`/`-0.0685`/`-0.1135`; separation x1.25 `-0.0332`/`-0.0473`/`-0.0923`.
- **Interpretation:** the ranking is rotation invariant (a positive, physically expected property) and strongly sensitive to multi-image geometry, but the response to second-image flux changes is direction-inconsistent across pipelines - flux-based reasoning is not stable across simulators.

## 2026-12-23 - Target-Side Feature Normalisation (	arget_normalization_v3.py)
- **Command:** python scripts/target_normalization_v3.py --n-boot 500 (73.1s) -> `reports/lens_physics_v3/target_normalization/` (+ 7 tests). LogReg trained per setting; target-only transforms fitted without labels. Tree models are invariant to per-feature monotone transforms *during training*; this experiment tested a scale-sensitive model (LogReg). A later combined-pipeline test showed that prediction-time moment matching moves objects across HistGB bin thresholds and hurts trees (`-0.116`/`-0.140`; see 2026-12-24 entry below).
- **Results (AUC none -> moment match):** MIXED `0.9326 -> 0.9324`; D1_TO_D2 `0.5937 -> 0.6028` (`+0.0092`, CI `+0.0003..+0.0172`); D2_TO_D1 `0.7589 -> 0.7785` (`+0.0196`, CI `+0.0114..+0.0285`). Target z-score / robust / quantile transforms significantly **hurt** everywhere.
- **Interpretation:** the first adaptation positive in both transfer directions **for LogReg**: matching target moments to the source is cheap and consistent, but closes only ~4-8% of the gap, is transductive, and does not carry over to HistGB trees (later combined-pipeline result: `-0.116`/`-0.140`).

## 2026-12-23 - Shift-Aware Fusion (shift_aware_fusion_v3.py)
- **Command:** python scripts/shift_aware_fusion_v3.py --n-boot 500 (63.1s) -> `reports/lens_physics_v3/shift_aware_fusion/` (+ 11 tests).
- **Results (AUC, feature/CNN/fixed 0.5/agreement):** MIXED `0.9806`/`0.9864`/`0.9902`/`0.9893`; D1_TO_D2 `0.7446`/`0.7103`/`0.7583`/`0.7501`; D2_TO_D1 `0.8946`/`0.5925`/`0.8049`/`0.8142`.
- **Interpretation:** agreement weighting improves the worst direction over fixed 0.5 (`+0.009`) but remains far below feature-only; agreement is a weak proxy for member reliability.

## 2026-12-23 - Extended Invariant Features (	rain_lens_extended_v3.py)
- **Command:** extraction python scripts/extract_lens_features_v2.py (93s, 119,049 objects) then python scripts/train_lens_extended_v3.py --n-boot 500 (43.0s) -> `reports/lens_physics_v3/extended_features/` (+ `src/lensed_agn/lens_features_v2.py`, 10 tests). Five new features: SED slope, band detection fraction, ring fraction, radial colour gradient, Einstein proxy; frozen 115 schema unchanged.
- **Results (base 115 -> extended 120):** MIXED `0.9806 -> 0.9809` (`+0.0002`), D1_TO_D2 `0.7446 -> 0.7388` (`-0.0058`), D2_TO_D1 `0.8946 -> 0.8965` (`+0.0019`).
- **Interpretation:** hand-crafted invariant features have saturated; improvement must come from representation learning, domain randomisation, or better data.

## 2026-12-23 - CNN Dihedral TTA (evaluate_cnn_tta_v3.py)
- **Command:** python scripts/evaluate_cnn_tta_v3.py --n-boot 500 (258.1s, CPU) -> `reports/lens_physics_v3/cnn_tta/` (+ 6 tests). Plain pass reproduces the saved predictions (max `|dp|` 0.0015, AUC equal to 1e-4).
- **Results (plain -> TTA):** MIXED `0.9864 -> 0.9882` (`+0.0018`, CI `+0.0015..+0.0022`); D1_TO_D2 `0.7103 -> 0.7164` (`+0.0060`); D2_TO_D1 `0.5925 -> 0.5876` (`-0.0049`).
- **Multi-seed:** superseded - later run on CUDA (`torch 2.14.1+cu130`) for three seeds; see the 2026-12-23 multi-seed entry below and `reports/cnn_v3_multiseed/`.

## 2026-12-23 - Submission Writer (write_submission_v3.py)
- **New:** `src/lensed_agn/submission.py` + CLI `scripts/write_submission_v3.py` (+ 16 tests). Schema-agnostic: configurable input/output columns, score transform (identity/rank/probability), clipping, binarisation, constant extra columns, and an optional required-ID list that fixes coverage and order. CSV/TSV/parquet output. Exercised with a fake schema (`candidate_id, lens_score, survey`); when the official schema is published only flags change.

## 2026-12-23 - Multi-Seed CNN (	rain_cnn_v3.py + ggregate_cnn_multiseed_v3.py)
- **Environment:** installed 	orch 2.14.1+cu130 (CUDA build) on the RTX 2050 4 GB; added --num-workers (HDF5 reads were ~20x the GPU compute per batch) and --settings to the training script.
- **Runs:** cnn4, seeds 42/101/202, all three settings -> `reports/cnn_v3_multiseed/` (+ 6 aggregation tests).
- **Results (mean +/- SD over seeds; ensemble):** MIXED `0.9879 +/- 0.0013` (ensemble `0.9901`); D1_TO_D2 `0.6659 +/- 0.0440` (`0.6815`); D2_TO_D1 `0.5661 +/- 0.0264` (`0.5691`). Per-seed D1_TO_D2 range `0.6224-0.7103`.
- **Interpretation:** the in-distribution CNN claim survives and the ensemble adds `+0.0014` AUC; under shift the single seed was optimistic and the seed spread (`0.044`) exceeds any CNN mitigation effect. The ensemble is significantly worse than the luckiest seed in both transfer directions. The CNN single-seed caveat in the README is replaced by three-seed means.

## 2026-12-24 - SVM Baselines (	rain_lens_svm_v3.py)
- **Command:** `python scripts/train_lens_svm_v3.py --n-boot 500` (89.9s) -> `reports/lens_physics_v3/svm/` (+ 8 tests). LinearSVC on the full train split and SVC(RBF) on a 12k stratified subsample; Platt scaling from training scores.
- **Results (AUC MIXED / D1_TO_D2 / D2_TO_D1):** linear `0.9323`/`0.5826`/`0.7636`; RBF `0.9688`/`0.7139`/`0.8580`; HistGB reference `0.9806`/`0.7446`/`0.8946`.
- **Interpretation:** no SVM beats HistGB, but the RBF kernel on only 12k objects is the second-best transfer model - the kernel matters far more than the loss.

## 2026-12-24 - Domain-Randomised Feature Training (domain_randomization.py, extract_lens_features_dr_v3.py, 	rain_lens_dr_v3.py)
- **Commands:** extraction 219s for 119,049 objects; comparison `140.1s` -> `reports/lens_physics_v3/domain_randomized_features/` (+ 11 tests). Randomises per-band blur <=1.5 px, flux scale, background, noise contrast and extra noise; morphology untouched.
- **Results (AUC clean / randomised rendering):** base `0.9806`/`0.9245` (MIXED), `0.7446`/`0.6930` (D1_TO_D2), `0.8946`/`0.8379` (D2_TO_D1); `base_plus_dr` `0.9780`/`0.9721`, `0.7328`/`0.7323`, `0.8726`/`0.8510`.
- **Interpretation:** randomisation robustly improves the randomised rendering (`+0.02..+0.05`, all CIs exclude 0) but significantly *hurts* clean transfer (`-0.003..-0.032`). The D1/D2 difference is not dominated by these nuisance axes, and augmentation-family invariance is not real-domain invariance.

## 2026-12-24 - Near-Duplicate Grouped Sensitivity (leakage_sensitivity_v3.py)
- **Command:** `python scripts/leakage_sensitivity_v3.py --n-boot 500` (66.4s) -> `reports/leakage_sensitivity_v3/` (+ 5 tests). All near-duplicate groups spanning train/val/test are removed and the benchmark re-evaluated.
- **Results (frozen full -> cleaned; removed-objects AUC; retrained cleaned):** MIXED `0.9806 -> 0.9769` (removed `0.9990`; retrained `0.9773`, 498 groups, 1,942 test objects); D1_TO_D2 `0.7446 -> 0.7425` (`0.8390`; `0.7361`, 65 objects); D2_TO_D1 `0.8946 -> 0.8845` (`0.9203`; `0.8893`, 1,587 objects).
- **Interpretation:** near-duplicate leakage is real (removed objects are near-perfectly recognised) but costs only `0.002-0.010` AUC - it does not drive the headline conclusions.

## 2026-12-24 - Multi-Seed TTA and Combined Pipeline (evaluate_cnn_tta_v3.py, combined_pipeline_v3.py)
- **TTA per seed:** MIXED `+0.0018`/`+0.0011`/`+0.0014`; D1_TO_D2 `+0.0060`/`+0.0030`/`+0.0030`; D2_TO_D1 `-0.0049`/`+0.0039`/`+0.0001` (seeds 42/101/202). TTA ensemble `0.9907`/`0.6844`/`0.5691`.
- **Combined pipeline** (`combined_pipeline_v3.py --n-boot 500`, 95.1s) -> `reports/lens_physics_v3/combined_pipeline/` (+ 5 tests): agreement-weighted fusion of the TTA ensemble with the feature model is the best MIXED score in the project (`0.9918`) but no combination beats the plain feature model under shift (D1_TO_D2 best fused `0.7438` vs `0.7446`; D2_TO_D1 `0.8085` vs `0.8946`).
- **Moment matching does not transfer from LogReg to HistGB:** it lowers AUC by `0.116`/`0.140` because prediction-time monotone re-scaling moves objects across the tree's bin thresholds. Trees are invariant to monotone transforms during training, not at prediction time.

## 2026-12-24 - Evidence-Consistency Audit, Recomputed CNN Comparisons, and Post-Hoc Disclosure
- **Audit:** [`../reports/AUDIT_INCONSISTENCIES_2026-12-24.md`](../reports/AUDIT_INCONSISTENCIES_2026-12-24.md) lists every inconsistency found against saved CSV/JSON/Parquet artifacts before edits (mixed single-seed/5-seed README table, RQ3/RQ9 single-seed CNN values, stale "all mitigations fail" wording, stale TTA/multi-seed/target-normalization statements, missing reproduce scripts, seed-scope gaps).
- **Recomputed paired deltas:** from saved test predictions (`paired_stratified_bootstrap_delta`, `n_boot=1000`, `seed=42`, settings/strata as benchmark). Saved `reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv`: seed-42 feature `lens_115` vs seed-42 CNN `-0.0057 / +0.0342 / +0.3022`; vs plain 3-seed CNN mean `-0.0095 / +0.0630 / +0.3255`; vs 3-seed TTA ensemble `-0.0101 / +0.0601 / +0.3256` (MIXED / D1_TO_D2 / D2_TO_D1). Feature five-seed means are copied separately from `multiseed_auc_summary.csv`.
- **Post-hoc disclosure:** [`../reports/MODEL_SELECTION_2026-12-24.md`](../reports/MODEL_SELECTION_2026-12-24.md) records target-test-informed choices (direction-specific feature preference, fusion weight sweep, agreement fusion, target moment matching, TTA, combined pipeline, retained defaults, top-1% mode) and proposes a pre-registered source-only minimax validation rule for January.
- **Docs corrected:** README key-results table/deltas/claims/reproduce block/seed caveats; EVIDENCE_SYNTHESIS RQ3/RQ4/RQ5/RQ7/RQ8/RQ9/RQ10/open questions; CURRENT_STATUS headline/caveats/priorities; RESEARCH_PLAN_JAN statuses; PROTOCOL_AUDIT disclosure/seed scope; addenda/notes in LENS_PHYSICS_REPORT, target_normalization, cnn_v3_multiseed, operational, shift_aware_fusion, combined_pipeline, physics_vs_fingerprint, CHALLENGE_CONTEXT, PROJECT_PLAN; legacy banners on PROJECT_HANDOFF/ELI5/E1_E2_E3_AUDIT.
- **Tests:** `python -m pytest -q` -> `259 passed, 2 warnings`.
- **Open/UNVERIFIED:** multi-seed re-runs of style decomposition, operational analysis, shift-aware/fixed fusion, and combined-pipeline feature member; official test metric/schema/prevalence; third simulator/real data; causal interactions behind the remaining D1 gap.

## 2026-12-24 - Retrieval Failure Audit and Second-Generation v4 Physics Features
- **Retrieval audit (`4b1ccd8`):** `reports/retrieval_audit_v3/REPORT.md` - saved seed-42 feature/CNN predictions re-analysed with candidate-retrieval metrics (recall at 0.1%/1% FPR, precision at fixed top-k budgets), paired stratified bootstrap (`n_boot=1000`, seed 42, strata `pipeline_code_class_code`), source-threshold transfer, failure-taxonomy bins, and contact sheets. Identified retrieval-specific v3 failure modes that motivated v4.
- **v4 features and benchmark (`a667276`, `501790f`, real extraction completed 2026-12-24):** 83 new features in seven groups (detection 16, pairs 21, geometry 10, arc 13, azimuthal 12, map coherence 3, scale/texture 8); full extraction `lens_features_v4.parquet` (`119,049 x 87`), incomplete `lens_features_v4_incomplete.parquet` (`80,947 x 89`), merged all-object `lens_features_v4_all.parquet` (`199,996 x 90`). Cross-band SED/log-ratio features use raw calibrated pixel flux and are not invariant to per-band scaling; shape/morphology features are affine-calibration invariant.
- **Five-seed main results** (`reports/lens_physics_v4/REPORT.md`, 90 HistGB runs, seeds 42/101/202/303/404; paired seed-42 stratified bootstrap `n_boot=1000`):
  - MIXED: `lens_v3_v4_198` `0.9854 +/- 0.0001` AUC (paired `+0.0048` vs `lens_115`, CI `+0.0041..+0.0056`; recall@1%FPR `+0.0393`, CI `+0.0189..+0.0644`); `lens_115` `0.9807 +/- 0.0002`; `lens_v4_83` `0.9741 +/- 0.0001`; `lens_v4_physics_core` `0.9726 +/- 0.0002`.
  - D1_TO_D2: `lens_v4_83` `0.8038 +/- 0.0014` (`+0.0618` AUC vs `lens_115` `0.7420 +/- 0.0060`); `lens_v4_physics_core` `0.8064 +/- 0.0046` (`+0.0644`); `lens_v3_v4_198` `0.8015 +/- 0.0047` (`+0.0594`). Bootstrap CIs exclude zero for both AUC and recall@1%FPR.
  - D2_TO_D1: `lens_v3_v4_198` `0.9012 +/- 0.0020` has the highest AUC (paired `+0.0047` vs `lens_115` `0.8965 +/- 0.0017`, CI `+0.0042..+0.0096`) but recall@1%FPR is `-0.0260` (CI `-0.0523..+0.0151`); v4-only sets are significantly worse (`lens_v4_83` `-0.0564`, `lens_v4_physics_core` `-0.0628` AUC vs `lens_115`).
  - Interpretation: v4 physics features strongly improve retrieval under D1->D2 and slightly improve ranking when combined with v3 (`lens_v3_v4_198`), but v4-only features lose D2->D1 ranking; target-test comparisons are post-hoc/target-informed because v4 design followed the v3 retrieval audit.
- **Predictions and provenance:** `experiments/lens_v4/` (180 prediction files) and `reports/lens_physics_v4/{runs,summary_main,paired_seed_deltas,paired_seed_delta_summary,bootstrap_deltas}.csv`, `main_retrieval_summary.png`, `v4_results.json` committed (`78b555f`); verifier feature extraction provenance added in `reports/lens_physics_v4/verifier_feature_provenance.json`.
- **Calibration-free lens-model verifier pilot** (`reports/lens_physics_v4/verifier_pilot/`, `scripts/train_lens_verifier_v4.py`, 45 five-seed fits + 42 parallel paired bootstraps `n_boot=1000`, strata `pipeline_code_class_code`; predictions in `experiments/lens_verifier_v4/`):
  - Standalone `verifier_13` (13 physical SIS/arc features): MIXED `0.9293 +/- 0.0003` AUC (`R@1%FPR` `0.4469`), D1_TO_D2 `0.7402 +/- 0.0022` (`R@1%FPR` `0.1953`), D2_TO_D1 `0.7798 +/- 0.0039` (`R@1%FPR` `0.1469`).
  - Under D1_TO_D2, `verifier_13` is competitive at low FPR despite similar/lower AUC vs `lens_115`: seed-42 paired `R@1%FPR` `+0.0764` (CI `+0.0528..+0.1014`) and `R@0.1%FPR` `+0.0960` (CI `+0.0540..+0.1176`), AUC `-0.0048` (CI `-0.0156..+0.0065`). It is significantly worse on MIXED and D2_TO_D1 AUC and recall.
  - Appending verifier columns: MIXED `lens_v4_83_plus_verifier` `0.9761` vs `lens_v4_83` `0.9741` (seed-42 `+0.0018` AUC, CI `+0.0013..+0.0024`; `R@1%FPR` `+0.0027`, CI includes 0); D2_TO_D1 `0.8518` vs `0.8400` (`+0.0078` AUC CI `+0.0049..+0.0107`; `R@1%FPR` `+0.0438` CI `+0.0249..+0.0728`); D1_TO_D2 `0.8014` vs `0.8038` (AUC `-0.0042` CI `-0.0073..-0.0012`, five-seed mean `R@1%FPR` `+0.0149` / 5-of-5 seeds positive but seed-42 CI includes 0). `lens_v4_physics_core_plus_verifier` shows the same pattern (MIXED `+0.0019`, D2_TO_D1 `+0.0073` AUC and `+0.0176` `R@1%FPR` CI `+0.0013..+0.0494`, D1_TO_D2 AUC `-0.0036`).
  - Source-validation-selected rank fusion (five-seed mean rank scores) picks baseline weight `1.0` for MIXED and D1_TO_D2 and `0.95` for D2_TO_D1. Selected fusion equals `lens_v4_83` for MIXED/D1_TO_D2 and gives a tiny D2_TO_D1 AUC gain (`+0.0017` for `lens_v4_83`, CI `+0.0014..+0.0021`; `R@1%FPR` `-0.0016`, CI includes 0). Fixed 0.5 fusion hurts AUC on MIXED (`-0.0107`) and D1_TO_D2 (`-0.0071`).
  - Interpretation: the calibration-free verifier carries genuine low-FPR physical signal under D1->D2 and adds small gains when appended (or 5% rank-fused under D2->D1), but standalone transfer is weak and the source-only selection rule rightly gives it near-zero weight. All verifier target-test results are post-hoc/target-informed exploratory evidence.
- **v4 feature ensembles and reliability-gated CNN fusion** (`reports/lens_physics_v4/ensemble/`, `scripts/ensemble_reliability_v4.py`, 197s, 84 paired bootstrap rows):
  - Source-validation-only selection chose `val_optimized_all6` (rank blend of `lens_v3_v4_198` with small weights on `lens_physics_core`/`lens_115`/`e1_56`) in MIXED (`val worst-pipeline AUC 0.9689`), D1_TO_D2 (`0.9975`), and D2_TO_D1 (`0.9765`).
  - Selected feature ensemble test results (ROC-AUC / R@1%FPR): MIXED `0.9858` / `0.7750`; D1_TO_D2 `0.8002` / `0.1763`; D2_TO_D1 `0.8993` / `0.3390`. Seed-42 paired bootstrap vs `single_lens_115` seed-average rank score: MIXED `+0.0048` AUC CI `+0.0042..+0.0054` and `+0.0437` R@1%FPR CI `+0.0235..+0.0650`; D1_TO_D2 `+0.0555` AUC CI `+0.0511..+0.0600` and `+0.0490` R@1%FPR CI `+0.0279..+0.0735`; D2_TO_D1 `+0.0013` AUC CI `-0.0010..+0.0037` and `-0.0078` R@1%FPR CI `-0.0539..+0.0247`. On D1_TO_D2 the single `lens_v4_83` rank ensemble remains higher (`0.8065` / `0.2098`).
  - Reliability gate `w_cnn = var_feat/(var_cnn+var_feat)` (mean CNN weight `0.249`/`0.342`/`0.361`) yields MIXED `0.9891` AUC / `0.8131` R@1%FPR, D1_TO_D2 `0.7746` / `0.1781`, D2_TO_D1 `0.7826` / `0.0824`. In MIXED it improves over the selected feature ensemble (`+0.0033` AUC CI `+0.0029..+0.0038`; `+0.0381` R@1%FPR) but is below fixed 0.5 (`0.9922`, `-0.0031` AUC) and agreement weighting (`0.9920`, `-0.0029` AUC). Under shift it hurts the feature ensemble (`-0.0257` D1_TO_D2 and `-0.1166` D2_TO_D1 AUC); on D1_TO_D2 it hurts less than fixed 0.5 (`+0.0086` AUC CI `+0.0053..+0.0116`) or agreement (`+0.0238` CI `+0.0193..+0.0282`) with similar R@1%FPR, and on D2_TO_D1 it is slightly below both.
  - Three-seed TTA CNN rank ensemble alone: MIXED `0.9909`, D1_TO_D2 `0.6741`, D2_TO_D1 `0.5671` AUC. All fusion rules/feature-combination candidates are exploratory/post-hoc on the same held-out splits; source-only selection is used for the ensemble member only and target labels are not used to choose any weight.
- **Masked-band all-object v4 benchmark** (`reports/lens_physics_v4/incomplete/`, `experiments/lens_v4_incomplete/`, `scripts/train_lens_v4_incomplete.py`, 351s, 30 five-seed fits, 9 paired bootstrap comparisons):
  - All `199,996` objects (`119,049` complete + `80,947` incomplete) with 83 v4 features; `complete_only` uses median imputation for incomplete rows, `combined_masked` uses native HistGB NaN handling. All-object splits: ALL_MIXED test 30,003 objects; ALL_D1_TO_D2 15,001; ALL_D2_TO_D1 15,002.
  - Five-seed mean all-object AUC / R@1%FPR: ALL_MIXED `combined_masked` `0.9705 +/- 0.0001` / `0.6168` vs `complete_only` `0.9672 +/- 0.0003` / `0.5754`; ALL_D1_TO_D2 `0.8066 +/- 0.0017` / `0.2178` vs `0.7886 +/- 0.0033` / `0.1617`; ALL_D2_TO_D1 `0.8407 +/- 0.0034` / `0.1992` vs `0.8318 +/- 0.0041` / `0.2174`.
  - Seed-42 paired bootstrap `combined_masked - complete_only` all objects: ALL_MIXED AUC `+0.0032` CI `+0.0026..+0.0037`, AP `+0.0035` CI `+0.0028..+0.0042`, R@1%FPR `+0.0465` CI `+0.0244..+0.0674`; ALL_D1_TO_D2 AUC `+0.0178` CI `+0.0147..+0.0208`, AP `+0.0260` CI `+0.0216..+0.0304`, R@1%FPR `+0.0516` CI `+0.0283..+0.0695`; ALL_D2_TO_D1 AUC `+0.0082` CI `+0.0060..+0.0101`, AP `+0.0014` CI `-0.0009..+0.0034`, R@1%FPR `-0.0247` CI `-0.0420..-0.0155`. So combined masked training improves ranking everywhere, but under D2->D1 low-FPR recall is lower than the median-imputed complete-only baseline.
  - Complete-test-subset paired AUC deltas: ALL_MIXED `-0.0006` CI `-0.0011..-0.0001`; ALL_D1_TO_D2 `+0.0083` CI `+0.0049..+0.0114`; ALL_D2_TO_D1 `+0.0064` CI `+0.0042..+0.0086`. Incomplete-test-subset AUC deltas: `+0.0076`, `+0.0210`, `+0.0096` (all CIs positive). Incomplete-test AUC by band count (ALL_MIXED combined vs complete-only): 2 bands `0.9459` vs `0.9074`, 3 bands `0.9642` vs `0.9495`, 4 bands `0.9668` vs `0.9630`.
  - Caveats: missing-band pattern is dataset-specific, validation thresholds differ between variants, and v4 features remain post-hoc/target-informed. Predictions saved in `experiments/lens_v4_incomplete/` (30 runs x val/test files) and report/summaries/provenance in `reports/lens_physics_v4/incomplete/`.
- **Small-scope masked-band self-supervised CNN pilot** (`reports/self_supervised_v4/`, `experiments/self_supervised_v4/`, `scripts/self_supervised_pilot_v4.py`, 1717.4s, CUDA):
  - One seed (42), 8,000-object stratified source-train subset per setting, complete-object HDF5 only; 3 InfoNCE epochs with dihedral + random band-mask views, then 4 supervised epochs for `pretrained` vs `scratch`, paired stratified bootstrap (`n_boot=1000`) on seed-42 test predictions. This is a feasibility pilot, not full 199,996-object masked pretraining.
  - MIXED: scratch `0.9158` AUC / `0.3590` R@1%FPR; pretrained `0.9262` / `0.4230`; paired `+0.0104` AUC CI `+0.0083..+0.0127`, `+0.0640` R@1%FPR CI `+0.0334..+0.0876`, AP `+0.0147` CI `+0.0114..+0.0182`, P@top1% `+0.0447` CI `+0.0168..+0.0782`.
  - D1_TO_D2: scratch `0.5655` / `0.0427`; pretrained `0.5492` / `0.0211`; paired `-0.0163` AUC CI `-0.0214..-0.0106`, `-0.0216` R@1%FPR CI `-0.0312..-0.0070`, AP `-0.0232`, P@top1% `-0.1910`. Source validation AUC was `0.9684`/`0.9592`, showing a large source-to-target drop.
  - D2_TO_D1: scratch `0.3345` / `0.0198`; pretrained `0.4176` / `0.0361`; paired `+0.0831` AUC CI `+0.0791..+0.0871`, `+0.0162` R@1%FPR CI `+0.0089..+0.0229`. Both arms remain near/below chance under shift and far below full-data feature baselines.
  - Interpretation: one-seed/subset pilot provides at most a feasibility signal (pretraining helps MIXED and the collapsed D2->D1 arm, hurts D1->D2); it does not test the 80,947 incomplete objects and cannot support a deployment claim. Checkpoints gitignored; predictions, histories, and reports committed.
- **v4 feature-group ablations** (`reports/lens_physics_v4/{summary_ablation.csv,ablation_heatmap.png,REPORT.md}`, `experiments/lens_v4/{setting}/v4_{only,minus}_*/seed_*/`, `scripts/train_lens_v4_features.py --suite ablation --n-boot 0`, 964.3s for 210 fits):
  - Seven v4 groups (`detection` 16, `pairs` 21, `geometry` 10, `arc` 13, `azimuthal` 12, `map_coherence` 3, `scale_texture` 8) evaluated as group-only and leave-one-group-out, 5 seeds x 3 settings, five-seed mean only (no ablation paired bootstrap); `v4_minus_detection` is identical to the main `lens_v4_physics_core` set.
  - MIXED: full `lens_v4_83` AUC / R@1%FPR `0.9741 / 0.6647`; every leave-one-out lowers mean AUC, most for `v4_minus_arc` `0.9672 / 0.6036` (-0.0069 / -0.0611), then `v4_minus_azimuthal` `0.9696 / 0.6308` (-0.0046 / -0.0339) and `v4_minus_scale_texture` `0.9716 / 0.6469` (-0.0025 / -0.0178); `v4_minus_geometry` is nearly neutral (`-0.0006` AUC). Best group-only MIXED is arc (`0.9395 / 0.4681`).
  - D1_TO_D2: full `0.8038 / 0.2032`; leave-one-out AUC drops are largest for `v4_minus_scale_texture` `0.7724 / 0.1917` (-0.0314 / -0.0115), `v4_minus_azimuthal` `0.7737 / 0.2004` (-0.0301 / -0.0028), and `v4_minus_pairs` `0.7899 / 0.1879` (-0.0139 / -0.0153). Removing map_coherence (`0.8118`, +0.0080 AUC, -0.0079 R@1%FPR) or geometry (`0.8116`, +0.0078 AUC, +0.0012 R@1%FPR) slightly raises mean AUC without a uniform retrieval gain. Pairs-only is the best group-only set (`0.7413 / 0.1957`): near full-set R@1%FPR with 21 features but 0.0625 lower AUC.
  - D2_TO_D1: full `0.8400 / 0.2029`; removing scale/texture (`0.8216 / 0.1631`, -0.0185 / -0.0398), azimuthal (`0.8236`, -0.0165), pairs (`0.8281`, -0.0120), or detection (`0.8337`, -0.0064) lowers AUC; `v4_minus_arc` raises AUC to `0.8640` (+0.0239) but lowers R@1%FPR to `0.1746` (-0.0283), while `v4_minus_map_coherence` lowers AUC (`0.8332`, -0.0068) but raises R@1%FPR (`0.2143`, +0.0114). Scale/texture-only is the best single group for D2 AUC (`0.8377 / 0.1846`), nearly matching full AUC.
  - Interpretation: full v4 combines complementary groups; arc dominates in-distribution, pairs-only is retrieval-efficient for D1_TO_D2, scale/texture is important under both transfer directions, and arc's D2 ranking vs low-FPR recall trade-off is metric-dependent. No ablation set is promoted to a default model; results are post-hoc diagnostics without paired error bars.
  - Note: `summary_ablation.csv` and `REPORT.md` section 4a/4b/4c were regenerated with `--skip-existing --n-boot 0` after the run; `v4_results.json` records `bootstrap_reused_from_saved=true` and reuses the saved 36-row main bootstrap table. All 210 run directories have val/test prediction parquets; the v4 script does not persist model checkpoints.
