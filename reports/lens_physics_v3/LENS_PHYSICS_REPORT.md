# Physics-Informed Multi-Band Features for Lensed-AGN Detection under Simulation Domain Shift (`raw_v3`)

**Date:** 2026-12-22
**Dataset:** `raw_v3` (199,996 objects; 119,049 with all five bands)
**Protocol:** frozen `splits_v3.json` (complete objects), `splits_v3_all.json` (all objects)
**Scripts:** [`train_lens_models_v3.py`](../../scripts/train_lens_models_v3.py), [`train_lens_incomplete_v3.py`](../../scripts/train_lens_incomplete_v3.py), [`analyze_lens_v3.py`](../../scripts/analyze_lens_v3.py), [`run_lens_domain_v3.py`](../../scripts/run_lens_domain_v3.py), [`train_lens_multiseed_v3.py`](../../scripts/train_lens_multiseed_v3.py)
**Machine-readable results:** `lens_v3_summary.csv`, `lens_v3_results.json`, `paired_bootstrap_deltas.csv`, `all_objects_summary.csv`, `analysis/analysis_summary.json`, `lens_domain_diagnostics.json`, `multiseed/multiseed_auc_summary.csv`

All numbers below are measured on held-out test splits and are copied from the
saved CSV/JSON artifacts.  Pixel values are uncalibrated; every statement about
flux, colour, or magnitude is relative, never an absolute astrophysical
measurement.

---

## 1. Research question

Can calibration-free, physically motivated multi-band features detect lensed
AGN while remaining robust to the strong differences between the two
simulation pipelines (D1 and D2), and which feature families carry the signal?

Three sub-questions are addressed:

1. **Do the new features help in-distribution (`MIXED`)?**
2. **Do they transfer across pipelines (`D1_TO_D2`, `D2_TO_D1`) better than the historical E1 features?**
3. **What is lost when an object is missing some bands, and can masked features recover it?**

## 2. Data and protocol

| Item | Value |
|---|---|
| Complete five-band objects | 119,049 |
| Objects missing ≥1 band | 80,947 (≈10% band missingness, independent/MCAR) |
| `MIXED` split | train 83,333 / val 17,857 / test 17,859 |
| `D1_TO_D2` split | train 41,796 / val 8,956 / test 8,902 |
| `D2_TO_D1` split | train 41,537 / val 8,901 / test 8,957 |

The all-object experiment adds the incomplete objects with the same frozen
assignments (ALL_MIXED test 30,003 objects, ALL_D1_TO_D2 15,001,
ALL_D2_TO_D1 15,002).

Every preprocessing step (scaling, imputation, threshold selection) is fit on
the training split only.  Pipeline identity is used only for stratified
resampling and evaluation breakdowns; it is never a model input.

## 3. Feature families

| Family | Count | Content |
|---|---|---|
| `e1_56` | 56 | Historical E1 table: absolute brightness, background/noise, crude per-band shape |
| `lens_115` | 115 | New physics-informed table (see below) |
| `e1_lens_171` | 171 | Concatenation of both |
| `lens_physics_core` | 90 | Shape/morphology + relative ratios + multi-peak only (excludes background/noise and brightness) |

`lens_115` is composed of:

- **background_noise (10):** per-band outer-annulus median and robust MAD noise.
- **brightness (15):** per-band peak S/N and summed-flux summaries.
- **shape_morphology (70):** radial light fractions, half-light radius (absolute
  and normalised), ellipticity, RMS radius, centroid offset, asymmetry,
  azimuthal sector concentration — all dimensionless where possible.
- **multi_band_relative (4):** dimensionless flux ratios between bands
  (not calibrated colours).
- **multi_peak (16):** peak count, top-two peak geometry, and per-band
  flux-ratio consistency of the two peaks.  Achromatic lensing predicts the
  same image flux ratio in every band, which is invariant to per-band zero
  points and global magnification.

For incomplete objects the same code is used with an explicit band mask:
features that need a missing band become `NaN` (never imputed from pixels).
`combined_masked` lets HistGradientBoosting handle `NaN` natively;
`complete_only` trains on complete objects only and median-imputes at test time.

## 4. Models and metrics

Classical models: Logistic Regression (standardised), Extra Trees (400 trees),
HistGradientBoosting.  Reported metrics: ROC-AUC and average precision with 95%
stratified bootstrap CIs (1000 resamples), recall at 1% and 0.1% FPR, precision
at 90% recall, balanced accuracy/F1 at the validation-selected F1 threshold,
Brier score, log loss, and 10-bin ECE.

## 5. Main results on complete objects (`MIXED`, seed 42)

A consolidated table with uncertainty for every model family (five-seed
t-intervals for feature models, bootstrap intervals for CNN and fusion) is in
[`definitive/DEFINITIVE_RESULTS.md`](definitive/DEFINITIVE_RESULTS.md), and the
protocol audit is in [`PROTOCOL_AUDIT.md`](PROTOCOL_AUDIT.md).

ROC-AUC (95% CI) on the held-out test split:

| Feature set | LogReg | Extra Trees | HistGB |
|---|---|---|---|
| `e1_56` | 0.8804 (0.8759–0.8856) | 0.9567 (0.9543–0.9593) | 0.9558 (0.9535–0.9586) |
| `lens_115` | 0.9326 (0.9291–0.9360) | 0.9771 (0.9755–0.9788) | **0.9807 (0.9792–0.9821)** |
| `e1_lens_171` | 0.9464 (0.9435–0.9495) | 0.9777 (0.9761–0.9794) | **0.9820 (0.9808–0.9836)** |
| `lens_physics_core` | 0.9209 | — | 0.9794 (0.9779–0.9808) |

Operational metrics for HistGB:

| Feature set | AP | R@1% FPR | R@0.1% FPR | P@90% recall | BalAcc@val-th | Brier | ECE |
|---|---|---|---|---|---|---|---|
| `e1_56` | 0.9559 | 0.5415 | 0.2653 | 0.8699 | 0.8824 | 0.0849 | 0.0287 |
| `lens_115` | 0.9813 | 0.7351 | 0.5052 | 0.9428 | 0.9260 | 0.0548 | 0.0237 |
| `e1_lens_171` | 0.9826 | 0.7316 | 0.5109 | 0.9504 | 0.9297 | 0.0526 | 0.0248 |
| `lens_physics_core` | 0.9800 | 0.7196 | 0.4857 | 0.9381 | 0.9226 | 0.0568 | 0.0243 |

Paired stratified bootstrap deltas (AUC, HistGB): `lens_115 − e1_56`
**+0.0248 (0.0227, 0.0267)**, `e1_lens_171 − e1_56` **+0.0262 (0.0243, 0.0279)**,
`lens_115 − e1_lens_171` **−0.0014 (−0.0019, −0.0009)**, and
`lens_physics_core − e1_56` **+0.0235 (0.0213, 0.0254)**.  Adding the E1 table on
top of `lens_115` gives only a small but consistent gain.

## 6. Cross-pipeline transfer

| Setting | `e1_56` HistGB | `lens_115` HistGB | `e1_lens_171` HistGB | `lens_physics_core` HistGB |
|---|---|---|---|---|
| `D1_TO_D2` | 0.6384 | 0.7446 | 0.7172 | **0.7627 (0.7523–0.7720)** |
| `D2_TO_D1` | 0.6550 | **0.8946 (0.8873–0.9012)** | 0.8725 | 0.8782 (0.8707–0.8851) |

Paired deltas (AUC, HistGB) relative to `e1_56`:

| Setting | `lens_115` | `e1_lens_171` | `lens_physics_core` |
|---|---|---|---|
| `D1_TO_D2` | +0.1061 (0.0957, 0.1160) | +0.0788 (0.0700, 0.0877) | **+0.1242 (0.1146, 0.1345)** |
| `D2_TO_D1` | **+0.2396 (0.2288, 0.2500)** | +0.2175 (0.2074, 0.2270) | +0.2232 (0.2119, 0.2338) |

Transfer remains far below in-distribution accuracy in both directions, but the
physics-informed features close a large part of the gap.  In the harder
`D1_TO_D2` direction the core subset (no absolute brightness/background) is the
best single family.

Within `MIXED`, per-pipeline AUC shows D2 is harder than D1 for every model:
`e1_56` HistGB D1 0.9813 / D2 0.9176; `lens_115` HistGB D1 0.9948 / D2 0.9565.

**Operating-point portability.** At the validation-selected F1 threshold, the
`lens_115` HistGB model has a 4.2% false-positive rate on `MIXED` D1
non-lenses but 11.0% on D2 non-lenses; when trained on D1 and applied to D2 the
target false-positive rate rises to 47.5% (true-positive rate 80.5%).  In the
other direction the target D1 false-positive rate is 23.4% (true-positive rate
86.1%).  A single probability threshold therefore does not transfer between
pipelines, even though ranking quality does (`operating_points_by_stratum.csv`).
The prevalence-aware consequences (precision, candidates per lens, and a
label-free top-X% operating mode) are quantified in
[`operational/OPERATIONAL_REPORT.md`](operational/OPERATIONAL_REPORT.md).

## 7. Feature-group ablations (HistGB test AUC)

| Group | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| background_noise (10) | 0.7310 | 0.5693 | 0.3827 |
| brightness (15) | 0.8953 | 0.5554 | 0.7059 |
| shape_morphology (70) | 0.9628 | 0.6412 | 0.8414 |
| multi_band_relative (4) | 0.8153 | 0.5584 | 0.7372 |
| multi_peak (16) | 0.8975 | 0.7480 | 0.7450 |
| lens_physics_core (90) | 0.9794 | 0.7627 | 0.8782 |

Shape/morphology is the strongest single family in every setting.  Multi-peak
evidence is the most transfer-stable small family in `D1_TO_D2` (0.7480) and
background/noise is the least transferable (0.3827 in `D2_TO_D1`, i.e. below
chance), consistent with the pipelines differing mainly in their noise and
background models.

**Band-wise ablation** (leave one band's 19 per-band features out; stack-level
ratios and multi-peak features stay in every run; `band_ablation/`):

| Variant | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| full `lens_115` | 0.9806 | 0.7446 | 0.8946 |
| without g | 0.9779 | 0.7419 | 0.8967 |
| without r | 0.9801 | **0.7307** | **0.8922** |
| without i | 0.9801 | **0.7544** | **0.8985** |
| without z | 0.9806 | 0.7520 | 0.8957 |
| without y | 0.9800 | 0.7520 | 0.8943 |

No single band is indispensable (the largest effect is 0.014 AUC): the
stack-level features carry most of the signal.  The `r` band is the most
consistently useful, while dropping `i` slightly *improves* both transfer
directions, so part of the i-band information is pipeline-dependent rather than
lens-related.

## 8. Pipeline separability of the features

A linear pipeline classifier (D1 vs D2) on the `MIXED` test objects:

| Feature set | overall AUC | lens-only AUC | non-lens AUC |
|---|---|---|---|
| `e1_56` | 0.9598 | 0.9730 | 0.9661 |
| `lens_115` | 0.9846 | 0.9940 | 0.9912 |
| `lens_physics_core` | 0.9692 | 0.9857 | 0.9852 |
| `e1_lens_171` | 0.9863 | 0.9954 | 0.9917 |

By group (overall AUC): multi_band_relative 0.7427, multi_peak 0.8242,
background_noise 0.9223, shape_morphology 0.9393, brightness 0.9452.  The
relative ratios and multi-peak consistency are the least pipeline-separable
families, which matches their transfer behaviour.

Permutation importance for the pipeline classifier (AUC drop, HistGB on
`lens_115`) shows that in-domain lens detection is dominated by shape and
multi-peak information: in `MIXED` shape 0.2307, multi_peak 0.0925,
multi_band_relative 0.0335, background 0.0132, brightness 0.0074.  In
`D2_TO_D1` brightness contributes 0.0007 ± 0.0007.

The most important individual features for lens detection (`MIXED`, HistGB)
are `r_radial_frac_2` (0.0143), `peak_pair_sed_corr` (0.0115), `peak_count`
(0.0109), `g_asymmetry` (0.0071), `g_centroid_offset_rel` (0.0066), and the
inter-band ratio features `color_ratio_i_z` (0.0063) and `color_ratio_z_y`
(0.0059).

A per-feature transfer analysis (univariate AUC, KS, directed AUC in both
pipeline directions, and seed stability of the importance) is in
[`feature_evidence/FEATURE_EVIDENCE_REPORT.md`](feature_evidence/FEATURE_EVIDENCE_REPORT.md).
The short version: multi-peak geometry and SED consistency plus asymmetry keep
their lens signal in both directions, while the relative band ratios and
centroid-offset features are important in-distribution but reverse across
pipelines.

## 9. Incomplete-band objects (all 199,996 objects)

| Setting | Variant | all AUC | complete AUC | incomplete AUC |
|---|---|---|---|---|
| ALL_MIXED | complete_only | 0.9700 | 0.9806 | 0.9502 |
| ALL_MIXED | combined_masked | **0.9759** | 0.9798 | **0.9696** |
| ALL_D1_TO_D2 | complete_only | 0.7297 | 0.7446 | 0.7089 |
| ALL_D1_TO_D2 | combined_masked | **0.7330** | 0.7387 | **0.7249** |
| ALL_D2_TO_D1 | complete_only | 0.8660 | 0.8946 | 0.8226 |
| ALL_D2_TO_D1 | combined_masked | **0.8930** | 0.9003 | **0.8821** |

Paired deltas (`combined_masked − complete_only`):

| Setting | all | complete | incomplete |
|---|---|---|---|
| ALL_MIXED | +0.0060 (0.0053, 0.0067) | −0.0008 (−0.0012, −0.0004) | +0.0193 (0.0173, 0.0212) |
| ALL_D1_TO_D2 | +0.0033 (−0.0002, 0.0070) | −0.0058 (−0.0094, −0.0021) | +0.0160 (0.0084, 0.0228) |
| ALL_D2_TO_D1 | +0.0270 (0.0243, 0.0301) | +0.0057 (0.0040, 0.0075) | +0.0595 (0.0533, 0.0659) |

Masked features with native `NaN` handling clearly help incomplete objects and
cost at most 0.006 AUC on complete ones.  Performance degrades gracefully with
the number of present bands (`ALL_MIXED`, `combined_masked`): 4 bands 0.9723,
3 bands 0.9605, 2 bands 0.9370 (n = 9,645 / 2,224 / 264).  By pipeline, the
incomplete-object AUC improves from 0.9762 to 0.9897 on D1 and from 0.9153 to
0.9373 on D2 (`ALL_MIXED`); `ALL_D2_TO_D1` incomplete D1 test objects improve
from 0.8226 to 0.8821.

As an integrity check, the complete-object subset here reproduces the main
benchmark exactly: `lens_115` HistGB `MIXED` 0.9806.

## 10. Comparison with the five-band CNN (CNN-4)

Paired deltas (`HistGB feature model − CNN-4`, seed-42 CNN predictions):

| Setting | `e1_56` | `lens_115` | `e1_lens_171` | `lens_physics_core` |
|---|---|---|---|---|
| MIXED | −0.0305 | −0.0057 | −0.0043 | −0.0070 |
| D1_TO_D2 | −0.0719 | +0.0342 | +0.0069 | **+0.0523** |
| D2_TO_D1 | +0.0626 | **+0.3022** | +0.2801 | +0.2858 |

The CNN remains best in-distribution (0.9864), where the best feature model is
0.9820.  Under pipeline shift the feature models are dramatically better than
the CNN, especially `D2_TO_D1` (+0.30 AUC).  The one non-significant cell is
`e1_lens_171` in `D1_TO_D2` (+0.0069, CI crosses zero, 90.5% of resamples positive).

## 11. Multi-seed robustness

Five seeds (42, 101, 202, 303, 404) of HistGB per feature set and setting
(`multiseed_auc_summary.csv`):

| Setting | `e1_56` | `lens_115` | `e1_lens_171` | `lens_physics_core` |
|---|---|---|---|---|
| MIXED | 0.9558 ± 0.0002 | 0.9807 ± 0.0002 | **0.9820 ± 0.0001** | 0.9794 ± 0.0001 |
| D1_TO_D2 | 0.6393 ± 0.0014 | 0.7420 ± 0.0060 | 0.7148 ± 0.0043 | **0.7620 ± 0.0021** |
| D2_TO_D1 | 0.6722 ± 0.0102 | **0.8965 ± 0.0017** | 0.8714 ± 0.0033 | 0.8799 ± 0.0038 |

(mean ± SD over seeds).  Paired per-seed deltas (`multiseed_delta_summary.csv`):

| Setting | `lens_115 − e1_56` | `lens_physics_core − e1_56` | `lens_physics_core − lens_115` |
|---|---|---|---|
| MIXED | +0.0248 ± 0.0004 (5/5) | +0.0235 ± 0.0002 (5/5) | −0.0013 ± 0.0003 (0/5) |
| D1_TO_D2 | +0.1028 ± 0.0060 (5/5) | **+0.1227 ± 0.0023 (5/5)** | +0.0200 ± 0.0047 (5/5) |
| D2_TO_D1 | **+0.2243 ± 0.0095 (5/5)** | +0.2077 ± 0.0087 (5/5) | −0.0166 ± 0.0041 (0/5) |

The seed spread is small (≤0.01 AUC) and the direction of every comparison is
consistent across all five seeds.  Which feature set is best under shift
depends on the target pipeline: the physics core without absolute brightness
wins `D1_TO_D2`, while the full `lens_115` wins `D2_TO_D1`.

## 12. Fusing the CNN and the physics-informed features

Rank-average fusion, `w * rank(lens_115 HistGB) + (1-w) * rank(CNN-4)` with
`w = 0.5` (`ensemble/ensemble_summary.csv`, `ensemble_paired_deltas.csv`,
`ensemble_weight_sweep.csv`).  Fused scores are ranks, not probabilities, so
only rank-based metrics (AUC, AP, recall@FPR) are interpreted for them.

| Setting | CNN-4 AUC | `lens_115` AUC | Fusion AUC | Fusion − CNN | Fusion − features |
|---|---|---|---|---|---|
| MIXED | 0.9864 | 0.9806 | **0.9902** | +0.0038 (0.0032, 0.0046) | +0.0096 (0.0087, 0.0104) |
| D1_TO_D2 | 0.7103 | 0.7446 | **0.7583** | +0.0480 (0.0426, 0.0537) | +0.0137 (0.0081, 0.0195) |
| D2_TO_D1 | 0.5925 | **0.8946** | 0.8049 | +0.2124 (0.2053, 0.2195) | −0.0897 (−0.0965, −0.0833) |

The weight sweep shows the fusion is only as good as its weakest member under
shift:

| `w` (feature weight) | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| 0.0 (CNN only) | 0.9864 | 0.7103 | 0.5925 |
| 0.4 | **0.9905** | 0.7526 | 0.7596 |
| 0.5 | 0.9902 | 0.7583 | 0.8049 |
| 0.6 | 0.9895 | **0.7607** | 0.8426 |
| 0.8 | 0.9864 | 0.7566 | 0.8831 |
| 1.0 (features only) | 0.9806 | 0.7446 | **0.8946** |

Equal-weight fusion is the best of both worlds in-distribution and in
`D1_TO_D2`, where both members still carry signal.  In `D2_TO_D1` the CNN is
near chance (0.5925) and every unit of weight given to it hurts; the optimal
weight is 1.0.  A deployment would therefore need a shift-aware weighting
rule, not a fixed blend.

**Why the asymmetry?**  Fusion gains require both members to be informative
*and* complementary.  The Spearman correlation between member scores is 0.907
in `MIXED`, 0.544 in `D1_TO_D2`, and 0.285 in `D2_TO_D1`
(`definitive/fusion_diagnostics.csv`).  `D2_TO_D1` has the most complementary
pair, but the CNN there is barely better than chance (AUC 0.5925), so its
"diversity" is mostly noise and the blend loses monotone AUC as CNN weight
grows.  `D1_TO_D2` combines moderate complementarity with two usable members
(0.7103 and 0.7446), which is the only regime where blending wins.  `MIXED` has
two strong but redundant members.  The best worst-case fixed weight across both
shift directions is `w = 0.6` (worst-case AUC 0.7607, vs 0.7583 at `w = 0.5`),
which is a compromise, not a solution.

## 13. Does source-fitted calibration transfer across pipelines?

Calibrators (Platt, isotonic) were fit on the **source validation** split and
applied to the **target test** split of the `lens_115` HistGB model
(`calibration/calibration_summary.csv`).  AUC/AP/recall@1%FPR are rank-based;
Brier, log loss, ECE, and the calibration slope `a` in
`logit(y) ~ a * logit(p) + b` describe probability quality.  Isotonic can
create ties in flat regions, which is why its AUC and recall move slightly.

| Setting | Method | AUC | Brier | Log loss | ECE | slope | intercept |
|---|---|---|---|---|---|---|---|
| MIXED | none | 0.9806 | 0.0548 | 0.1860 | 0.0237 | 1.305 | −0.052 |
| MIXED | Platt | 0.9806 | **0.0540** | **0.1788** | **0.0051** | **1.004** | −0.027 |
| MIXED | isotonic | 0.9805 | 0.0543 | 0.1796 | 0.0045 | 0.979 | −0.021 |
| D1_TO_D2 | none | 0.7446 | **0.2403** | **0.7453** | **0.1709** | 0.426 | −0.345 |
| D1_TO_D2 | Platt | 0.7446 | 0.2467 | 0.8164 | 0.1862 | 0.339 | −0.269 |
| D1_TO_D2 | isotonic | 0.7438 | 0.2421 | 0.9674 | 0.1770 | 0.278 | −0.235 |
| D2_TO_D1 | none | 0.8946 | **0.1325** | **0.4234** | **0.0554** | 0.828 | −0.380 |
| D2_TO_D1 | Platt | 0.8946 | 0.1351 | 0.4473 | 0.0673 | 0.658 | −0.386 |
| D2_TO_D1 | isotonic | 0.8943 | 0.1354 | 0.5167 | 0.0639 | 0.587 | −0.415 |

In-distribution, calibration works as intended: the slope moves from 1.305 to
1.004 and ECE drops from 0.0237 to 0.0051.  **It does not transfer.**  On the
other pipeline the uncalibrated slope is already far from 1 (0.43 and 0.83), and
source-fitted Platt/isotonic makes both Brier and ECE slightly worse, because
the target distortion is not the source distortion.  Post-hoc calibration is
therefore not a substitute for domain adaptation here.

## 14. Domain-robust feature selection

A stability score `2*|AUC-0.5|*(1-KS)` was computed for every feature on the
**MIXED training split only** (univariate lens AUC and D1-vs-D2 KS), and the
top-`k` features were retrained and evaluated on all settings
(`robust_selection/robust_selection_summary.csv`).  The control is the mean of
three random subsets of the same size.

| Setting | k | Selected AUC | Random AUC (mean ± SD) | Full `lens_115` |
|---|---|---|---|---|
| MIXED | 10 | 0.9253 | 0.9267 ± 0.0241 | **0.9806** |
| MIXED | 20 | 0.9529 | 0.9548 ± 0.0056 | **0.9806** |
| MIXED | 40 | 0.9639 | 0.9720 ± 0.0016 | **0.9806** |
| MIXED | 80 | 0.9758 | 0.9788 ± 0.0003 | **0.9806** |
| D1_TO_D2 | 10 | 0.6990 | 0.6522 ± 0.0979 | 0.7446 |
| D1_TO_D2 | 20 | **0.7493** | 0.6906 ± 0.0464 | 0.7446 |
| D1_TO_D2 | 40 | 0.7354 | 0.7299 ± 0.0086 | 0.7446 |
| D1_TO_D2 | 80 | 0.7290 | 0.7377 ± 0.0014 | 0.7446 |
| D2_TO_D1 | 10 | 0.8639 | 0.7769 ± 0.0969 | **0.8946** |
| D2_TO_D1 | 20 | 0.8726 | 0.8214 ± 0.0276 | **0.8946** |
| D2_TO_D1 | 40 | 0.8596 | 0.8795 ± 0.0036 | **0.8946** |
| D2_TO_D1 | 80 | 0.8644 | 0.8893 ± 0.0125 | **0.8946** |

The score identifies transfer-friendly features at small `k` (it beats the
random control by up to 0.087 AUC under shift), but it never beats using all
115 features except marginally in `D1_TO_D2` at `k = 20`.  In-distribution it
is slightly *worse* than random subsets at every `k`, so the score trades
discriminative power for pipeline invariance rather than improving both.  The
top-ranked features are per-band asymmetry, second radial light fractions,
relative half-light radii, `peak_pair_sed_corr`, and log flux ratios; the
bottom-ranked include ellipticity, third radial fractions, and per-band noise,
which are either weakly discriminative or strongly pipeline-dependent.

## 15. Test-time BatchNorm adaptation (AdaBN) of the CNN

AdaBN re-estimates the CNN's BatchNorm statistics on unlabeled target images
without changing weights.  `adabn_target` adapts on the target test images
(transductive, no labels); `adabn_source` is a control that adapts on source
validation images instead (`adabn/adabn_summary.csv`).

| Setting | Arm | AUC | AP | R@1% FPR | Brier | ECE |
|---|---|---|---|---|---|---|
| MIXED | source | 0.9864 | 0.9864 | 0.7669 | 0.0464 | 0.0213 |
| MIXED | AdaBN target | 0.9865 | 0.9865 | 0.7712 | 0.0460 | 0.0179 |
| MIXED | AdaBN source (control) | 0.9864 | 0.9864 | 0.7684 | 0.0461 | 0.0179 |
| D1_TO_D2 | source | **0.7103** | **0.7248** | **0.1320** | **0.2811** | 0.2385 |
| D1_TO_D2 | AdaBN target | 0.6331 | 0.6607 | 0.0884 | 0.3288 | 0.2892 |
| D1_TO_D2 | AdaBN source (control) | 0.6779 | 0.6945 | 0.0915 | 0.3156 | 0.2876 |
| D2_TO_D1 | source | **0.5925** | **0.5958** | **0.0418** | **0.3356** | **0.2901** |
| D2_TO_D1 | AdaBN target | 0.5778 | 0.5785 | 0.0387 | 0.3573 | 0.3235 |
| D2_TO_D1 | AdaBN source (control) | 0.5853 | 0.5890 | 0.0401 | 0.3479 | 0.3063 |

Paired bootstrap AUC deltas (`adabn/adabn_paired_deltas.csv`):

| Setting | AdaBN target − source | AdaBN target − AdaBN source |
|---|---|---|
| MIXED | +0.0001 (−0.0001, 0.0003) | +0.0001 (0.0000, 0.0001) |
| D1_TO_D2 | **−0.0772 (−0.0834, −0.0713)** | −0.0448 (−0.0496, −0.0401) |
| D2_TO_D1 | **−0.0147 (−0.0185, −0.0106)** | −0.0076 (−0.0117, −0.0033) |

AdaBN does not rescue the CNN under pipeline shift: it is neutral
in-distribution and significantly harmful on the other pipeline, and adapting
on target images is worse than the source-adaptation control in `D1_TO_D2`.
This is consistent with the earlier mitigation results (CORAL, DANN) and with
the very high pipeline separability of the CNN embeddings: matching first-order
BN statistics is not enough when the target representations differ this much.
A negative result, reported as such.

## 16. Controlled image interventions (`raw_v3`)

Frozen `lens_115` HistGB; one image property is changed at a time on the test
images, and the paired stratified bootstrap compares each arm with the
untransformed control (`interventions/intervention_summary.csv`,
`intervention_paired_deltas.csv`).

| Setting | none | background subtracted | background + noise normalised | blurred σ=1 | brightness ×0.5 | noise matched |
|---|---|---|---|---|---|---|
| MIXED | **0.9806** | 0.9750 | 0.8966 | 0.9718 | 0.9742 | 0.9802 |
| D1_TO_D2 | 0.7446 | 0.7489 | 0.7038 | **0.7527** | 0.7094 | 0.7419 |
| D2_TO_D1 | 0.8948 | 0.8926 | 0.8269 | 0.8693 | **0.8985** | 0.8946 |

Paired AUC deltas versus `none` (95% bootstrap CI):

| Intervention | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| background subtracted | −0.0056 (−0.0064, −0.0048) | +0.0044 (0.0032, 0.0055) | −0.0022 (−0.0027, −0.0017) |
| background + noise normalised | **−0.0840** (−0.0878, −0.0800) | −0.0407 (−0.0517, −0.0305) | −0.0679 (−0.0738, −0.0623) |
| blurred σ=1 | −0.0088 (−0.0102, −0.0075) | +0.0081 (0.0020, 0.0144) | −0.0256 (−0.0301, −0.0213) |
| brightness ×0.5 | −0.0065 (−0.0074, −0.0057) | −0.0351 (−0.0394, −0.0309) | +0.0037 (0.0027, 0.0047) |
| noise matched | −0.0005 (−0.0009, −0.0001) | −0.0026 (−0.0052, −0.0001) | −0.0002 (−0.0012, 0.0007) ns |

The `none` control reproduces the benchmark exactly for `MIXED` and to `2e-4`
for `D2_TO_D1` (HDF5 vs FITS round-off).

**No single-property intervention closes the gap.**  The largest effect is the
background + noise normalisation, which also rescales source flux - it shows
that the model depends on the overall intensity scale, not that noise
normalisation itself is harmful (a deliberate confound, stated in the script).
Blurring helps the hardest `D1_TO_D2` direction slightly but hurts
`D2_TO_D1`; halving brightness does the opposite; upward noise matching is
essentially neutral.  The shift is therefore not explained by any one of sky
level, noise scale, PSF-like smoothing, or brightness scale alone - consistent
with the feature evidence that morphology measurements themselves differ
between pipelines.

## 17. Limitations and claim boundaries

- Pixel values are uncalibrated; "brightness", "colour ratio", and "flux" are
  relative to the cutout's own zero point.  No absolute magnitudes, physical
  sizes, or calibrated colours are claimed.
- The official challenge metric and test-set composition are still unpublished;
  the available challenge context is summarised in
  [`reports/CHALLENGE_CONTEXT.md`](../CHALLENGE_CONTEXT.md), and the repo's
  frozen protocol and standard metrics are used in the meantime.
- Cross-pipeline AUC remains low (≈0.73–0.89); these models are not yet
  deployable across domains.
- Band missingness in `raw_v3` is simulated as independent (MCAR); real survey
  missingness may be correlated with brightness and would need re-validation.
- `combined_masked` is a stronger learner as well as seeing more data; the
  complete-object delta (−0.0008 in MIXED) bounds the masking cost, but part of
  the incomplete-object gain is extra training data.
- The CNN reference in the historical sections of this report is a single seed
  (42); feature-model results are five-seed means.  That limitation is now
  superseded by the 3-seed plain/TTA CNN and combined-pipeline evaluations; see
  the 2026-12-24 addendum below.  The seed-42 comparisons in this report remain
  valid for seed 42 and are not multi-seed re-runs.
- AdaBN is transductive: it uses the unlabeled target test images. It is a
  diagnostic of how much first-order BN statistics can recover, not a
  label-free deployment claim.
- The classic pipeline-report limitations of `raw_v3` (two simulators, no real
  observations) bound every transfer conclusion.

## 18. Reproduce

```powershell
python scripts/train_lens_models_v3.py --n-boot 1000
python scripts/train_lens_incomplete_v3.py --seeds 42 --n-boot 1000
python scripts/analyze_lens_v3.py --n-boot-paired 1000
python scripts/run_lens_domain_v3.py --n-boot 1000
python scripts/train_lens_multiseed_v3.py --seeds 42 101 202 303 404 --n-boot 1000
python scripts/ensemble_lens_cnn_v3.py --n-boot 1000
python scripts/calibrate_lens_v3.py
python scripts/select_robust_features_v3.py
python scripts/adapt_cnn_v3.py --n-boot 1000
python scripts/run_image_interventions_v3.py --n-boot 1000
```

## 19. Addendum (2026-12-24): multi-seed CNN and newer follow-ups

This addendum records later evidence that updates the seed scope of this
historical report; the earlier seed-42 tables are retained as the original
record.

- **Plain CNN (3 seeds, 42/101/202):** `0.9879 ± 0.0013` `MIXED`,
  `0.6659 ± 0.0440` `D1_TO_D2`, `0.5661 ± 0.0264` `D2_TO_D1`; seed ensemble
  `0.9901/0.6815/0.5691`.  The single seed-42 CNN (`0.9864/0.7103/0.5925`) was
  optimistic under shift.
- **Dihedral TTA:** evaluated for all three seeds; 3-seed TTA ensemble
  `0.9907/0.6844/0.5691`.  Combined pipeline with 3-seed TTA CNN and seed-42
  feature model: best `MIXED` `0.9918` (agreement fusion), but no shift gain
  (fixed 0.5 plain `0.7438/0.7949`; agreement `0.7347/0.8085`; plain feature
  `0.7446/0.8946`).
- **Paired updates (seed-42 feature predictions):** feature vs plain 3-seed CNN
  mean `-0.0095 / +0.0630 / +0.3255`, vs 3-seed TTA ensemble `-0.0101 / +0.0601
  / +0.3256` (`MIXED / D1_TO_D2 / D2_TO_D1`), saved in
  `analysis/cnn_multiseed_paired_deltas.csv`.
- **Target moment matching** is LogReg-specific: it helps LogReg (`+0.0092 /
  +0.0196`) but hurts HistGB (`-0.116 / -0.140`) because prediction-time
  rescaling moves objects across learned bin thresholds; trees are invariant to
  monotone transforms during training, not at prediction time.
- **Interventions and baselines:** matched-PSF and morphology interventions,
  SVM baselines, domain-randomised training, leakage sensitivity, extended
  features, and shift-aware fusion are reported in their subdirectories and in
  `reports/EVIDENCE_SYNTHESIS.md`.  None closes the transfer gap; the best
  direction-dependent feature models are `physics_core` five-seed `0.7620` in
  `D1_TO_D2` and `lens_115` five-seed `0.8965` in `D2_TO_D1`.
- **Seed scope still open:** fixed-weight fusion, shift-aware fusion,
  operational evaluation, and style decomposition remain seed-42 analyses;
  multi-seed re-runs are UNVERIFIED.  Post-hoc target-test-informed choices are
  disclosed in `reports/MODEL_SELECTION_2026-12-24.md`.
