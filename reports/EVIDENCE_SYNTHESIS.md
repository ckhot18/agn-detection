# Evidence Synthesis Against the Research Questions (`raw_v2` + `raw_v3`)

**Date:** 2026-12-23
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
| Domain-shift diagnostics (`raw_v3`) | [`domain_shift_v3/DOMAIN_SHIFT_REPORT.md`](domain_shift_v3/DOMAIN_SHIFT_REPORT.md) |
| Physics-informed features and all follow-ups | [`lens_physics_v3/LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md) |
| Earlier `raw_v2` phases (CORAL, DANN, interventions, ablations) | `reports/*_v2/*_REPORT.md` |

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

`raw_v3` complete objects, HistGB / CNN-4:

| Setting | `lens_115` | CNN-4 |
|---|---|---|
| MIXED | 0.9807 | 0.9864 |
| D1_TO_D2 | 0.7446 | 0.7103 |
| D2_TO_D1 | 0.8946 | 0.5925 |

The gap persists across classical models and the CNN, and it is much larger in
`D1_TO_D2` for the feature model but much larger in `D2_TO_D1` for the CNN.
Within `MIXED`, D2 objects are consistently harder (HistGB `lens_115`: D1
0.9948 vs D2 0.9565).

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
- The model's seed stability is good (5-seed AUC SD ≤ 0.006 in every setting),
  and permutation importance ranks are stable across seeds (pairwise Spearman
  ≈ 0.944).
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
  (embedding separability, AdaBN, fusion behaviour).

## RQ5 - Which feature groups are necessary or harmful?

**Status: supported.**

HistGB test AUC by group:

| Group | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| background_noise (10) | 0.7310 | 0.5693 | **0.3827** |
| brightness (15) | 0.8953 | 0.5554 | 0.7059 |
| shape_morphology (70) | 0.9628 | 0.6412 | 0.8414 |
| multi_band_relative (4) | 0.8153 | 0.5584 | 0.7372 |
| multi_peak (16) | 0.8975 | 0.7480 | 0.7450 |
| lens_physics_core (90) | 0.9794 | **0.7627** | 0.8782 |
| full `lens_115` | 0.9807 | 0.7446 | **0.8946** |

Background/noise is actively harmful under shift (below chance in `D2_TO_D1`).
Removing it and absolute brightness costs almost nothing in-distribution
(core 0.9794 vs 0.9807) and improves `D1_TO_D2` (+0.018), while `D2_TO_D1`
prefers the full set. There is no single best subset for both directions.

## RQ6 - Which data properties are associated with model failure?

**Status: partial.**

- Background/noise features are both the most pipeline-separable and the least
  transferable group, consistent with noise/background differences driving
  failures.
- A fixed probability threshold does not transfer: `lens_115` HistGB flags 4.2%
  of D1 non-lenses but 11.0% of D2 non-lenses in `MIXED`, and 47.5% of target
  non-lenses in `D1_TO_D2` at the source-selected threshold.
- Per-band, brightness, PSF and pixel-scale attributions are not isolated in
  `raw_v3`; the controlled interventions of RQ7 give the strongest evidence so
  far, and they were run on `raw_v2`.

## RQ7 - Can controlled interventions test the suspected mechanisms?

**Status: partial (run on `raw_v2` and, for background removal, on `raw_v3`).**

The `raw_v2` image-intervention and paired-bootstrap phases found that
background/noise normalization reduces pipeline separability (0.994 → 0.975)
with asymmetric transfer effects (`D2_TO_D1` +0.057, `D1_TO_D2` -0.068,
significant in the paired bootstrap).

On `raw_v3`, single-property interventions on the test images of the frozen
`lens_115` HistGB model give paired AUC deltas (`interventions/`): background
subtraction −0.0056 (`MIXED`), +0.0044 (`D1_TO_D2`), −0.0022 (`D2_TO_D1`);
background + noise normalisation (which also rescales flux) −0.084 / −0.041 /
−0.068; Gaussian blur σ=1 −0.009 / +0.008 / −0.026; brightness ×0.5 −0.006 /
−0.035 / +0.004; upward noise matching ≈ 0.  No single property closes the gap,
so the shift is not explained by sky level, noise scale, PSF-like smoothing, or
brightness alone.  Interventions on band-wise distributions and on morphology
remain open.

## RQ8 - Which mitigation methods improve generalisation?

**Status: supported as a mostly negative result, with one clear positive.**

| Method | Result |
|---|---|
| Physics-informed features (this project) | **Positive:** `D1_TO_D2` +0.106, `D2_TO_D1` +0.240 AUC over E1 (HistGB, paired CIs exclude 0) |
| Masked features for missing bands | **Positive:** incomplete-object AUC 0.9502 → 0.9696 (`ALL_MIXED`) |
| Domain-robust feature selection | Mixed: beats random subsets under shift, not the full set except marginally in `D1_TO_D2`; worse in `MIXED` |
| CNN + feature rank fusion | Mixed: best in `MIXED` (0.9902) and `D1_TO_D2` (0.7583), but fixed weights hurt `D2_TO_D1` (0.8049 vs 0.8946) |
| Source-fitted probability calibration | Negative under shift: ECE 0.0237 → 0.0051 in `MIXED`, but 0.1709 → 0.1862 (`D1_TO_D2`) and 0.0554 → 0.0673 (`D2_TO_D1`) |
| AdaBN test-time adaptation (CNN) | Negative: `D1_TO_D2` -0.077, `D2_TO_D1` -0.015 AUC |
| CORAL (`raw_v2`) | Negative: `-0.010` / `-0.061` |
| DANN (`raw_v2`) | Small positive in `D2_TO_D1` (0.5003 → 0.5849), no `D1_TO_D2` gain |

The pattern is that **better features** help far more than **alignment tricks**
on this shift.

## RQ9 - How do classical ML and CNNs compare?

**Status: supported.**

- In-distribution the CNN is best (0.9864 vs 0.9807).
- Cross-pipeline the feature model is better in both directions
  (`D1_TO_D2` +0.034, `D2_TO_D1` +0.302 AUC, paired).
- The CNN costs hours of GPU training; HistGB trains in seconds.
- Fusion improves on both in `MIXED` and `D1_TO_D2`, but equal weighting is
  unsafe in `D2_TO_D1` where the CNN is near chance - combining predictions
  does not hide the CNN's weakness unless the weighting is shift-aware.
- Member-score Spearman correlations are 0.907 (`MIXED`), 0.544 (`D1_TO_D2`),
  and 0.285 (`D2_TO_D1`): complementarity is necessary but not sufficient for a
  fusion gain, both members must also be informative.
- Operational comparison at 5% prevalence (weighted AP): fusion is best in
  `MIXED` (0.902) and `D1_TO_D2` (0.279), while `lens_115` is best in
  `D2_TO_D1` (0.512).  A label-free top-1% flagging mode keeps high purity but
  finds only ≈2% of lenses; see
  [`lens_physics_v3/operational/OPERATIONAL_REPORT.md`](lens_physics_v3/operational/OPERATIONAL_REPORT.md).

## RQ10 - How far can the findings generalise?

**Status: partial.**

- Feature-model results are stable across five seeds (direction consistent in
  5/5 for every comparison).
- CNN results are three-seed means (42/101/202): `0.9879 ± 0.0013` MIXED, `0.6659 ± 0.0440` D1_TO_D2, `0.5661 ± 0.0264` D2_TO_D1. TTA and fusion remain seed 42.
- Only two simulated pipelines exist here; no third pipeline, and no real
  observational validation.  The official challenge test set is not released,
  so external validation remains blocked
  ([`lens_physics_v3/EXTERNAL_VALIDATION.md`](lens_physics_v3/EXTERNAL_VALIDATION.md)).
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
shape/multi-peak information is both predictive and comparatively transferable;
background/noise features hurt transfer; naive calibration, AdaBN, CORAL and
fixed-weight fusion do not fix shift.

**Not supported / open:** that any tested method closes the cross-pipeline gap;
that the CNN attends to lens morphology rather than nuisance structure (raw_v3
not tested); that the missing-band results apply to non-MCAR missingness; that
the conclusions hold on a third simulator or real data.

## Open questions for the next phase

1. Can a shift-aware weighting (from the pipeline classifier's confidence) make
   CNN-feature fusion safe in both directions?
2. Do the `raw_v2` intervention conclusions reproduce on `raw_v3`?
3. Is the remaining `D1_TO_D2` gap driven by the noise/background model or by
   morphology differences?
4. Would masked self-supervised pretraining on all 199,996 objects reduce the
   dependence on absolute brightness features?
