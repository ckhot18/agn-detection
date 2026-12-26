# Evidence Synthesis Against the Research Questions (`raw_v2` + `raw_v3`)

**Date:** 2026-12-23 (revised 2026-12-24; v4 follow-ups added 2026-12-26)
**Scope:** every experiment committed in this repository, summarised per
[`docs/RESEARCH_QUESTIONS.md`](../docs/RESEARCH_QUESTIONS.md) (RQ1-RQ10).
**Status labels:** *supported* (measured, consistent), *partial* (measured with
important gaps or mixed directions), *not tested* (no experiment yet).
Numbers are quoted from the saved reports and CSVs; pixel values throughout are
uncalibrated, so all brightness/colour statements are relative.

## Evidence base

| Area | Report |
|---|---|
| Dataset audit, manifests, splits | [`dataset_audit_v3/audit_report.md`](dataset_audit_v3/audit_report.md) |
| Classical + CNN baselines (`raw_v3`) | `baseline_v3/baseline_v3_summary.csv`, `cnn_v3/cnn_v3_summary.csv` |
| Multi-seed CNN | [`cnn_v3_multiseed/REPORT.md`](cnn_v3_multiseed/REPORT.md), `lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv` |
| Domain-shift diagnostics (`raw_v3`) | [`domain_shift_v3/DOMAIN_SHIFT_REPORT.md`](domain_shift_v3/DOMAIN_SHIFT_REPORT.md) |
| Physics-informed features and all follow-ups | [`lens_physics_v3/LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md) |
| Candidate-retrieval failure audit | [`retrieval_audit_v3/REPORT.md`](retrieval_audit_v3/REPORT.md) |
| Second-generation v4 features and main benchmark | [`lens_physics_v4/REPORT.md`](lens_physics_v4/REPORT.md) |
| v4 feature ensemble and reliability-gated fusion | [`lens_physics_v4/ensemble/REPORT.md`](lens_physics_v4/ensemble/REPORT.md) |
| Calibration-free lens-model verifier pilot | [`lens_physics_v4/verifier_pilot/REPORT.md`](lens_physics_v4/verifier_pilot/REPORT.md) |
| Masked-band all-object v4 benchmark | [`lens_physics_v4/incomplete/REPORT.md`](lens_physics_v4/incomplete/REPORT.md) |
| Masked-band SSL CNN feasibility pilot | [`self_supervised_v4/REPORT.md`](self_supervised_v4/REPORT.md) |
| Interventions and mitigations (2026-12-23/24) | `lens_physics_v3/{psf_matching,morphology_interventions,target_normalization,shift_aware_fusion,extended_features,cnn_tta,svm,domain_randomized_features,combined_pipeline}/` |
| Near-duplicate leakage sensitivity | [`leakage_sensitivity_v3/REPORT.md`](leakage_sensitivity_v3/REPORT.md) |
| Earlier `raw_v2` phases (CORAL, DANN, interventions, ablations) | [`archive/reports/`](../archive/reports/) (`*_v2/*_REPORT.md`, archived) |
| Post-hoc choices and January selection rule | [`MODEL_SELECTION_2026-12-24.md`](MODEL_SELECTION_2026-12-24.md), [`JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`](JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md) |

All v4 feature, ensemble/fusion, verifier, masked-band, and SSL results use the
frozen `raw_v3` splits and are post-hoc/target-informed where noted below; they
are exploratory evidence on these two simulators, not prospective validation.

---

## RQ1 - What are the actual differences between the datasets?

**Status: supported (for image-derived features), partial for causes.**

- Every one of the 115 physics-informed features is significantly different
  between pipelines by a KS test after FDR correction (fraction significant =
  1.0 in each feature group, both in lens-only and non-lens-only subsets;
  `lens_feature_domain_group_summary.csv`).
- The largest median KS distances are for brightness (0.355 overall) and
  background/noise (0.311); the smallest for relative band ratios (0.245) and
  shape/morphology (0.241).
- Differences survive when matching on class: the pipeline classifier is
  ≈0.98-0.99 in both the lens-only and non-lens-only subsets, so they are not
  explained by different lens fractions.
- The differences are present in all five bands (per-band E1 diagnostics in
  [`domain_shift_v3/DOMAIN_SHIFT_REPORT.md`](domain_shift_v3/DOMAIN_SHIFT_REPORT.md)).
- Which simulation mechanism causes them is *not* established; the repository
  only measures their statistical signature.

## RQ2 - How easily can the simulation pipeline be identified?

**Status: supported.**

| Features | Pipeline AUC (overall) | Lens-only | Non-lens-only |
|---|---|---|---|
| E1 historical (`e1_56`) | 0.9600 | 0.9731 | 0.9661 |
| New physics-informed (`lens_115`) | 0.9846 | 0.9940 | 0.9912 |
| Physics core (`lens_physics_core`) | 0.9692 | 0.9857 | 0.9852 |
| CNN-4 embeddings | 0.9993 | 0.9998 | 0.9993 |

Pipeline identity is highly predictable from image-derived information alone.
The CNN's frozen embeddings are almost perfectly separable, which is the main
reason CNN transfer is poor.

## RQ3 - How large is the effect of domain shift on lens detection?

**Status: supported; the gap is strongly asymmetric.**

`raw_v3` complete objects, five-seed HistGB / three-seed CNN-4 (seeds 42/101/202):

| Setting | `lens_115` (HistGB, 5-seed mean ± SD) | CNN-4 (3-seed mean ± SD) |
|---|---|---|
| MIXED | 0.9807 ± 0.0002 | 0.9879 ± 0.0013 |
| D1_TO_D2 | 0.7420 ± 0.0060 | 0.6659 ± 0.0440 |
| D2_TO_D1 | 0.8965 ± 0.0017 | 0.5661 ± 0.0264 |

The gap persists across classical models and the CNN. It is much larger in
`D1_TO_D2` for the feature model and much larger in `D2_TO_D1` for the CNN.
Seed-42-only reference values (used in the main paired test: `lens_115`
`0.9806/0.7446/0.8946`, CNN `0.9864/0.7103/0.5925`) show the same pattern; the
single CNN seed was optimistic under shift. Within `MIXED`, D2 objects are
consistently harder (seed-42 HistGB `lens_115`: D1 0.9948 vs D2 0.9565).

## RQ4 - What information are the models using?

**Status: partial (classical models well measured, CNN only indirectly).**

- Group permutation importance for `lens_115` HistGB (`MIXED`, AUC drop):
  shape/morphology 0.231, multi-peak 0.093, relative band ratios 0.033,
  background/noise 0.013, brightness 0.007.
- Top individual features: `r_radial_frac_2`, `peak_pair_sed_corr`,
  `peak_count`, `g_asymmetry`, `g_centroid_offset_rel`, `color_ratio_i_z`,
  `color_ratio_z_y`.
- Shape and multi-peak features are also the most transferable groups
  (Section RQ5), so the features that drive detection are not only the most
  domain-sensitive ones.
- The model's seed stability is good (`lens_115` 5-seed AUC SD ≤ 0.006 in every
  setting), and permutation importance ranks are stable across seeds (pairwise
  Spearman ≈ 0.944).
- Per-feature transfer (direction learned on source train, directed AUC on
  target test) separates physical from simulation-dependent signal:
  `multi_peak` features have the highest median two-direction transfer (0.597),
  relative band ratios the lowest (0.349).  `peak_pair_sed_corr` is the best
  combination of discrimination, importance, and transfer (0.727 AUC, 0.745 /
  0.710 directed AUC); 33/115 features fall below chance on at least one target
  and 32/115 change direction between D1 and D2.  Details in
  [`lens_physics_v3/feature_evidence/FEATURE_EVIDENCE_REPORT.md`](lens_physics_v3/feature_evidence/FEATURE_EVIDENCE_REPORT.md).
- CNN attention/saliency was studied in the `raw_v2` image-intervention phase,
  not repeated for the `raw_v3` checkpoint; the CNN evidence here is indirect
  (embedding separability, AdaBN, fusion behaviour). The physics-vs-fingerprint
  decomposition uses seed-42 saved predictions and has not been re-run for the
  3-seed CNN (UNVERIFIED for multi-seed CNN).

## RQ5 - Which feature groups are necessary or harmful?

**Status: supported.**

HistGB test AUC by group (seed-42 main benchmark; five-seed means for
`lens_physics_core`/`lens_115` are quoted below and in RQ3):

| Group | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| background_noise (10) | 0.7310 | 0.5693 | **0.3827** |
| brightness (15) | 0.8953 | 0.5554 | 0.7059 |
| shape_morphology (70) | 0.9628 | 0.6412 | 0.8414 |
| multi_band_relative (4) | 0.8153 | 0.5584 | 0.7372 |
| multi_peak (16) | 0.8975 | 0.7480 | 0.7450 |
| lens_physics_core (90) | 0.9794 | **0.7627** | 0.8782 |
| full `lens_115` | 0.9806 | 0.7446 | **0.8946** |

Background/noise is actively harmful under shift (below chance in `D2_TO_D1`).
Removing it and absolute brightness costs almost nothing in-distribution
(five-seed means: core 0.9794 vs full 0.9807) and improves `D1_TO_D2` by +0.020
(0.7620 vs 0.7420), while `D2_TO_D1` prefers the full set (0.8965 vs 0.8799).
There is no single best subset for both directions.

Second-generation v4 feature benchmark (five-seed HistGB mean; post-hoc and
target-informed; [`lens_physics_v4/REPORT.md`](lens_physics_v4/REPORT.md)):

| Feature set | MIXED AUC / R@1%FPR | D1_TO_D2 AUC / R@1%FPR | D2_TO_D1 AUC / R@1%FPR |
|---|---|---|---|
| `e1_56` | 0.9558 / 0.5420 | 0.6393 / 0.0805 | 0.6722 / 0.0610 |
| `lens_115` | 0.9807 / 0.7304 | 0.7420 / 0.1210 | 0.8965 / 0.3468 |
| `lens_physics_core` (90) | 0.9794 / 0.7167 | 0.7620 / 0.1362 | 0.8799 / 0.3066 |
| `lens_v4_83` | 0.9741 / 0.6647 | 0.8038 / 0.2032 | 0.8400 / 0.2029 |
| `lens_v4_physics_core` (67) | 0.9726 / 0.6554 | 0.8064 / 0.2076 | 0.8337 / 0.2006 |
| `lens_v3_v4_198` | 0.9854 / 0.7704 | 0.8015 / 0.1763 | 0.9012 / 0.3630 |

v4 features raise `D1_TO_D2` retrieval substantially (seed-42 paired bootstrap
vs `lens_115`: `lens_v4_physics_core` +0.0607 AUC / +0.0845 R@1%FPR;
`lens_v3_v4_198` +0.0566 / +0.0665) and the v3+v4 union improves `MIXED`
(+0.0048 / +0.0393). They do not replace v3 everywhere: v4-only sets lose
`D2_TO_D1` ranking, while `lens_v3_v4_198` has the best `D2_TO_D1` AUC but a
small R@1%FPR loss. The 14-set v4 group-only/leave-one-group-out ablation suite
(five-seed means; no paired ablation error bars) shows complementary group
effects: every leave-one-out lowers `MIXED` AUC (arc most, `-0.0069`);
`D1_TO_D2` depends most on scale/texture (`-0.0314` removed) and azimuthal
(`-0.0301`), while pairs-only reaches `0.1957` R@1%FPR with only 21 features
against the full set's `0.2032`; under `D2_TO_D1`, removing arc raises AUC
(`+0.0239`) but lowers R@1%FPR (`-0.0283`), and scale/texture-only nearly
matches the full AUC. No group-only set replaces the full set. Details in
[`lens_physics_v4/REPORT.md`](lens_physics_v4/REPORT.md).

## RQ6 - Which data properties are associated with model failure?

**Status: partial.**

- Background/noise features are both the most pipeline-separable and the least
  transferable group, consistent with noise/background differences driving
  failures.
- A fixed probability threshold does not transfer: `lens_115` HistGB flags 4.2%
  of D1 non-lenses but 11.0% of D2 non-lenses in `MIXED`, and 47.5% of target
  non-lenses in `D1_TO_D2` at the source-selected threshold.
- Per-band leaves-out, brightness, PSF, and morphology interventions were run on
  `raw_v3` (RQ7); pixel-scale and interaction attributions are not isolated.
  The controlled interventions of RQ7 give the strongest evidence so far, and
  exact causal attribution remains partial.

## RQ7 - Can controlled interventions test the suspected mechanisms?

**Status: partial - controlled interventions rule out several single-property
explanations, but do not identify the cause.**

The `raw_v2` image-intervention and paired-bootstrap phases found that
background/noise normalization reduces pipeline separability (0.994 -> 0.975)
with asymmetric transfer effects (`D2_TO_D1` +0.057, `D1_TO_D2` -0.068,
significant in the paired bootstrap).

On `raw_v3`, single-property interventions on the test images of the frozen
`lens_115` HistGB model give paired AUC deltas (`interventions/`): background
subtraction −0.0056 (`MIXED`), +0.0044 (`D1_TO_D2`), −0.0022 (`D2_TO_D1`);
background + noise normalisation (which also rescales flux) −0.084 / −0.041 /
−0.068; Gaussian blur σ=1 −0.009 / +0.008 / −0.026; brightness ×0.5 −0.006 /
−0.035 / +0.004; upward noise matching ≈ 0. No single property closes the gap.

The matched-PSF intervention (`psf_matching/`, seed-42 feature model) found
that D2 is broader than D1 in every band; blurring D1 to match D2 significantly
hurts `MIXED` D1 (`0.9948 -> 0.9511`, paired `-0.0437`) and `D2_TO_D1` target
(`0.8948 -> 0.7038`, paired `-0.1911`), while pipeline-probe AUC does not fall
(`0.9845 -> 0.9869`). PSF difference is real, but matching it does not remove
separability and destroys useful lens morphology.

Morphology interventions (`morphology_interventions/`, 4,000-object cap,
seed-42 feature model): `rot90` changes AUC by at most `0.0008` (not
significant); second-image flux ×0.25 gives paired AUC deltas `-0.0118`
(`MIXED`), `+0.0071` (`D1_TO_D2`, 94% of resamples >0), `-0.0127` (`D2_TO_D1`);
×2.0 gives `-0.0018 / -0.0228 / -0.0049`; peak-separation ×0.75 gives
`-0.0833 / -0.0685 / -0.1135`; ×1.25 gives `-0.0332 / -0.0473 / -0.0923`. The
ranking is rotation-invariant and multi-image-geometry-sensitive, but the flux
response is direction-inconsistent across pipelines.

Domain-randomised feature training (RQ8) also fails to improve clean transfer.
No single-property intervention on `raw_v3` closes the transfer gap; the shift
appears distributed and feature-specific rather than caused by one background,
noise, PSF, brightness, or morphology parameter. Interactions and the exact
causal mechanism remain open.

## RQ8 - Which mitigation methods improve generalisation?

**Status: supported as a mostly negative result - no tested method closes the
gap, though several give small or model-specific gains.**

| Method | Result |
|---|---|
| Physics-informed features (this project) | **Positive:** five-seed mean paired AUC gain over E1 `+0.0248 ± 0.0004` MIXED, `+0.1028 ± 0.0060` D1_TO_D2, `+0.2243 ± 0.0095` D2_TO_D1 (5/5 seeds positive) |
| Masked features for missing bands | **Positive (seed 42):** incomplete-object AUC 0.9502 → 0.9696 (`ALL_MIXED`), +0.0160 D1, +0.0595 D2; complete-object cost ≤0.006 AUC |
| Domain-robust feature selection | Mixed: beats random subsets under shift and marginally beats full `lens_115` in D1 at k=20 (0.7493 vs 0.7446), but is below the full set in MIXED and D2 and worse than random in MIXED |
| Fixed CNN + feature rank fusion (seed-42 CNN, w=0.5) | Mixed: MIXED 0.9902, D1_TO_D2 0.7583, D2_TO_D1 0.8049 vs feature `0.9806/0.7446/0.8946`; equal weighting hurts D2_TO_D1. Weight sweep optimal w (0.4/0.6/1.0) is diagnostic only |
| Agreement-weighted fusion (seed-42 CNN) | Improves the worst direction over fixed 0.5 (`0.8049 → 0.8142`) but stays far below feature-only (`0.8946`); MIXED 0.9893, D1_TO_D2 0.7501 |
| Target moment matching (LogReg) | **Small positive in both directions:** 0.5937 → 0.6028 (+0.0092), 0.7589 → 0.7785 (+0.0196); neutral MIXED; transductive; z-score/robust/quantile transforms hurt |
| Target moment matching (HistGB, combined pipeline) | **Negative:** D1_TO_D2 −0.1157 (`-0.116`), D2_TO_D1 −0.1400 (`-0.140`); prediction-time rescaling moves objects across learned bin thresholds. Tree invariance holds for training-time monotone transforms, not prediction-time re-scaling |
| CNN dihedral TTA | Small consistent gain in MIXED/D1_TO_D2 for all three seeds; mixed in D2_TO_D1; 3-seed TTA ensemble `0.9907/0.6844/0.5691`; not a transfer fix |
| Combined pipeline (moment matching + 3-seed TTA + fusion) | Best MIXED score `0.9918` (agreement plain), but no shift gain: fixed 0.5 plain `0.7438/0.7949`, agreement plain `0.7347/0.8085` vs plain feature `0.7446/0.8946`; moment-matched variants worse |
| Source-fitted probability calibration | Negative under shift: ECE 0.0237 → 0.0051 in `MIXED`, but 0.1709 → 0.1862 (`D1_TO_D2`) and 0.0554 → 0.0673 (`D2_TO_D1`) |
| AdaBN test-time adaptation (CNN) | Negative: `D1_TO_D2` −0.077, `D2_TO_D1` −0.015 AUC |
| CORAL (`raw_v2`) | Negative: `-0.010` / `-0.061` |
| DANN (`raw_v2`) | Small positive in `D2_TO_D1` (0.5003 → 0.5849), no `D1_TO_D2` gain |
| SVM baselines | No beat: linear `0.9323/0.5826/0.7636`, RBF (12k subsample) `0.9688/0.7139/0.8580`; both below HistGB reference (`0.9806/0.7446/0.8946`, seed 42) |
| Domain-randomised feature training | Positive on randomised renderings (`+0.02..+0.05`), negative on clean transfer (`-0.003..-0.032`) |
| Extended 120 invariant features | Neutral: `+0.0002/-0.0058/+0.0019` vs 115 |
| Second-generation v4 physics features | **Positive for retrieval under shift:** `D1_TO_D2` AUC/R@1%FPR rises from `0.7420/0.1210` (`lens_115`) to `0.8064/0.2076` (`lens_v4_physics_core`) and `0.8015/0.1763` (`lens_v3_v4_198`); `MIXED` also improves (`0.9854/0.7704`, union) but v4-only sets lose `D2_TO_D1`; post-hoc/target-informed |
| Calibration-free lens-model verifier | Mixed: standalone `verifier_13` matches `lens_115` under `D1_TO_D2` on AUC (`0.7402` vs `0.7420`) and improves R@1%FPR (`+0.0764` paired); weak in `MIXED`/`D2_TO_D1`; appended columns improve `MIXED`/`D2_TO_D1` AUC but slightly lower `D1_TO_D2` AUC; source-val fusion selects weight 1.0 (`MIXED`/`D1_TO_D2`) or 0.95 (`D2_TO_D1`, negligible gain) |
| v4 feature ensemble + reliability-gated CNN fusion | Mixed: selected `val_optimized_all6` reaches `0.9858/0.8002/0.8993` AUC; reliability gate gives `0.9891` MIXED (R@1%FPR `0.8131`) but hurts under shift (`0.7746/0.7826` AUC); fixed-0.5 and agreement fusion reach `0.9922/0.9920` MIXED but remain below feature-only under shift; exploratory/post-hoc |
| Masked-band v4 combined training (all 199,996 objects) | **Positive ranking gain:** native-NaN `combined_masked` vs median-imputed `complete_only` all-object AUC `+0.0032/+0.0178/+0.0082` (ALL_MIXED/ALL_D1_TO_D2/ALL_D2_TO_D1, seed-42 paired bootstrap); incomplete-object gains larger (`+0.0076/+0.0210/+0.0096`); caveat `ALL_D2_TO_D1` R@1%FPR `-0.0247` |
| Masked-band SSL CNN pilot | Feasibility only (1 seed, 8,000-object subset, complete objects): pretrained − scratch AUC `+0.0104` MIXED, `-0.0163` D1_TO_D2, `+0.0831` D2_TO_D1; all test AUCs far below full-data baselines and near/below chance under shift |
| Near-duplicate leakage sensitivity | Removing cross-split near-duplicate groups costs `0.0037/0.0021/0.0101` AUC (frozen full → cleaned `0.9769/0.7425/0.8845`); retrained cleaned `0.9773/0.7361/0.8893`; leakage is real but does not drive the conclusions |
| Operational label-free top-1% mode (seed-42 models) | High purity (~1.0 for fusion) but only ~2% recall; no stable high-recall threshold cross-pipeline |

The pattern is that **better features** help far more than **alignment or
adaptation tricks** on this shift; none of the tested mitigations closes the
gap, and several small gains are model-, seed-, or direction-specific.
Second-generation v4 physics features strengthen this pattern for `D1_TO_D2`
retrieval, while v4 reliability gating, the calibration-free verifier, and the
small-scope masked SSL pilot do not close the shift gap (details above).
Target-test-informed choices among these methods are disclosed in
[`MODEL_SELECTION_2026-12-24.md`](MODEL_SELECTION_2026-12-24.md); the v4
feature design, verifier, ensemble candidates, and post-hoc evaluations are
also disclosed there and in the v4 reports. The source-only rule for the
January test set was frozen on 2026-12-26 in
[`JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`](JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md)
(config `january_selection_freeze_2026-12-26.json`).

## RQ9 - How do classical ML and CNNs compare?

**Status: supported (with three-seed CNN caveat).**

- In-distribution the plain CNN is better than the best feature model on
  average: three-seed CNN `0.9879 ± 0.0013` vs five-seed `lens_115`
  `0.9807 ± 0.0002` (best feature set `e1_lens_171` `0.9820 ± 0.0001`). The
  plain 3-seed CNN ensemble reaches `0.9901`, the 3-seed TTA ensemble `0.9907`,
  and post-hoc agreement fusion of the TTA CNN with the feature model `0.9918`.
- Cross-pipeline the feature model is better in both directions: `lens_115`
  five-seed `0.7420 ± 0.0060` / `0.8965 ± 0.0017` vs CNN three-seed
  `0.6659 ± 0.0440` / `0.5661 ± 0.0264`. From saved seed-42 feature
  predictions, paired AUC deltas (feature − CNN) are:
  - vs seed-42 CNN: −0.0057 MIXED, +0.0342 D1_TO_D2 (`+0.0236..+0.0456`),
    +0.3022 D2_TO_D1 (`+0.2902..+0.3149`);
  - vs plain 3-seed CNN mean: −0.0095 MIXED, +0.0630 D1 (`+0.0518..+0.0741`),
    +0.3255 D2 (`+0.3136..+0.3383`);
  - vs 3-seed TTA ensemble: −0.0101 MIXED, +0.0601 D1 (`+0.0493..+0.0713`),
    +0.3256 D2 (`+0.3135..+0.3385`).
  All shift-direction intervals exclude zero; the feature side is seed 42 in
  these paired comparisons because no per-seed feature test predictions were
  saved. Recomputed table:
  `lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv`.
- The CNN costs hours of GPU training; HistGB trains in seconds.
- Fusion results are mixed and seed-scoped. Seed-42 fixed `w=0.5` fusion
  improves on seed-42 members in MIXED (`0.9902`) and D1_TO_D2 (`0.7583`), but
  D2_TO_D1 (`0.8049`) is worse than features (`0.8946`) because the CNN is near
  chance there (`0.5925`). The combined 3-seed TTA pipeline reaches
  `0.9918/0.7347/0.8085`: best in MIXED, neutral/below feature in D1_TO_D2,
  clearly worse in D2_TO_D1. Combining predictions does not hide the CNN's
  weakness unless both members are informative and weighted appropriately;
  weight-sweep optima (`0.4/0.6/1.0`) are diagnostic only.
- Member-score Spearman correlations (seed-42 fixed fusion) are 0.907
  (`MIXED`), 0.544 (`D1_TO_D2`), and 0.285 (`D2_TO_D1`): complementarity is
  necessary but not sufficient for a fusion gain; both members must also be
  informative.
- Operational comparison at 5% prevalence (seed-42 models; weighted AP): fusion
  is best in `MIXED` (0.902) and `D1_TO_D2` (0.279), while `lens_115` is best in
  `D2_TO_D1` (0.512). A label-free top-1% flagging mode keeps high purity but
  finds only ≈2% of lenses; it has not been re-run for the 3-seed TTA/combined
  pipeline. See
  [`lens_physics_v3/operational/OPERATIONAL_REPORT.md`](lens_physics_v3/operational/OPERATIONAL_REPORT.md).
- v4 follow-ups keep the same ordering: feature-only models remain stronger
  than CNNs under shift. The source-validation-selected v4 feature ensemble
  reaches `0.9858/0.8002/0.8993` AUC, whereas the three-seed TTA CNN alone is
  `0.9909/0.6741/0.5671`; inverse-variance reliability-gated fusion reaches
  `0.9891/0.7746/0.7826` (below fixed-0.5 and agreement fusion in `MIXED`, and
  below the best feature-only model in both shift directions). The standalone
  calibration-free verifier is competitive at low FPR in `D1_TO_D2` but much
  weaker in `MIXED`/`D2_TO_D1`.

## RQ10 - How far can the findings generalise?

**Status: partial.**

- Feature-model results are stable across five seeds (direction consistent in
  5/5 for every comparison).
- CNN results are three-seed means (42/101/202): `0.9879 ± 0.0013` MIXED,
  `0.6659 ± 0.0440` D1_TO_D2, `0.5661 ± 0.0264` D2_TO_D1. TTA was evaluated
  for all three seeds; the combined pipeline uses the 3-seed TTA ensemble.
  Fixed-weight fusion, shift-aware fusion, operational evaluation, style
  decomposition, and the feature member of the combined pipeline use seed-42
  predictions; multi-seed re-runs of those analyses remain open/UNVERIFIED.
- The CNN architecture scope is narrow: only the small five-band `CNN-4` was
  tested here. ResNet-style or larger networks, ImageNet/astronomy pretrained
  CNNs, and Fourier domain adaptation were not evaluated, so the comparison
  supports "features transfer better than this small CNN", not claims about
  modern CNNs generally.
- Only two simulated pipelines exist here; no third pipeline, and no real
  observational validation.  The official challenge test set is not released,
  so external validation remains blocked
  ([`lens_physics_v3/EXTERNAL_VALIDATION.md`](lens_physics_v3/EXTERNAL_VALIDATION.md)).
- v4/follow-up limits: all v4 features, verifier features, ensemble/fusion
  candidates, and target-test comparisons are post-hoc/target-informed on the
  frozen splits; the masked-band missingness pattern is `raw_v3`-specific and
  its validation thresholds differ between variants; the SSL pilot uses one
  seed, an 8,000-object subset, and complete objects only. These results do not
  validate on a third pipeline, real observations, or the official test data.
- The simulation family is intrinsically self-similar: same-ID simsets are
  independent, but a full scan finds near-duplicate images across unrelated
  IDs with no usable grouping threshold, so object-level splits cannot
  guarantee independent fields
  ([`splits_v3/GROUPING_DECISION.md`](splits_v3/GROUPING_DECISION.md)).
- Test sets are balanced (~50% lenses) while the challenge validation set is
  realistic; precision-like numbers are reported per assumed prevalence and
  ROC-AUC / recall at fixed FPR remain the prevalence-independent summaries.
- The conclusions about relative feature groups and mitigation failures should
  be treated as specific to these two simulators until externally validated.

---

## Supported vs. unsupported claims (one-glance)

**Supported:** pipeline identity is highly predictable from images; domain
shift severely degrades lens detection and is asymmetric; physics-informed
normalised features transfer much better than absolute E1 features;
second-generation v4 physics features further improve `D1_TO_D2` retrieval and
a v3+v4 union improves `MIXED`; shape/multi-peak information is both predictive
and comparatively transferable; background/noise features hurt transfer; no
tested mitigation closes the cross-pipeline gap, and several methods (naive
calibration, AdaBN, CORAL, fixed-weight fusion, target moment matching on
trees, reliability-gated CNN fusion under shift, small-scope masked SSL under
`D1_TO_D2`) are negative or direction-mixed while a few give small or
model-specific gains; native-NaN masked-band v4 training improves all-object
ranking over median imputation.

**Not supported / open:** that any tested method closes the cross-pipeline gap;
that the v4, verifier, ensemble, masked-band, or SSL follow-ups validate
prospectively or on a third simulator/real data (all are post-hoc on two
simulators); that the CNN attends to lens morphology rather than nuisance
structure (raw_v3 not tested); that the missing-band results apply to
non-MCAR missingness; that the style decomposition or operational/fusion
conclusions hold for the 3-seed CNN (not re-run); that a small-scope SSL pilot
establishes full-data masked pretraining value; that the conclusions hold on a
third simulator or real data.

## Open questions for the next phase

1. Which local feature interactions explain the remaining `D1_TO_D2` gap,
   given that single-property background/noise/brightness/PSF interventions,
   morphology interventions, and domain-randomised training do not close it?
2. Would full-data masked self-supervised pretraining (including the 80,947
   incomplete objects) or TENT/FDA-style adaptation improve transfer without
   target labels? The one-seed 8,000-object complete-only pilot is only a
   feasibility signal (mixed by direction and far below full baselines).
3. Do the style decomposition, operational evaluation, and fusion conclusions
   survive re-running with the 3-seed plain/TTA CNN? (UNVERIFIED)
4. Which source-only validation criterion best predicts unknown-pipeline
   transfer? The minimax source-validation rule proposed in
   [`MODEL_SELECTION_2026-12-24.md`](MODEL_SELECTION_2026-12-24.md) and
   frozen on 2026-12-26 in
   [`JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md`](JANUARY_SELECTION_RULE_FROZEN_2026-12-26.md)
   still needs prospective validation without target-test peeking.
5. Once the official validation/test metric, schema, prevalence, and pipeline
   mix are released, does the frozen source-only rule outperform the current
   direction-dependent defaults?
6. Do the conclusions hold on a third simulator or real observations? External
   validation remains blocked.
