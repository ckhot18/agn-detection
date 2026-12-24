# CURRENT STATUS

**Last updated:** 2026-12-24
**Current phase:** `raw_v3` Evidence Audit, Post-Hoc Disclosure, and Source-Only January Selection Rule
**Headline new results:** style axis does not explain lens detection (`reports/physics_vs_fingerprint/`); matched PSF is not the fingerprint and harms AUC; target moment matching helps LogReg only (+0.0092/+0.0196) and hurts HistGB trees (-0.116/-0.140); no tested mitigation closes the transfer gap. Post-hoc choices and the January selection rule are in [`reports/MODEL_SELECTION_2026-12-24.md`](../reports/MODEL_SELECTION_2026-12-24.md); the consistency audit is in [`reports/AUDIT_INCONSISTENCIES_2026-12-24.md`](../reports/AUDIT_INCONSISTENCIES_2026-12-24.md). The submission writer is ready for the January schema.
**Latest dataset version:** `raw_v3` (`data/raw/all_data`, `901,298` FITS files / `199,996` objects / `119,049` complete 5-band objects)
**Current Git branch:** `main`

## Completed
- Phases 1–10: Dataset audit, manifest/splits/EDA, classical baselines, domain-shift diagnostics, feature-group ablation, image interventions, paired bootstrap, and CORAL.
- Phase 11: Improved 5-Band CNN (`CNN-4`: `0.9601 ± 0.0042` `MIXED` AUC on `raw_v2`).
- Phase 11D: Domain-Adversarial 5-Band CNN (`DANN`, $\lambda_{\text{grl}}=0.25$) on `raw_v2`.
- `raw_v3` audit, manifest, HDF5 conversion, splits, E1/CNN baselines, and domain-shift diagnostics (E1 pipeline AUC `0.9600`; CNN-4 embedding `0.9993`).
- `raw_v3` physics-informed multi-band features (115 features) plus masked extraction for all `80,947` incomplete-band objects, all-object splits, and the lens benchmark/ablations (see [`LENS_PHYSICS_REPORT.md`](../reports/lens_physics_v3/LENS_PHYSICS_REPORT.md)). Unless labeled five-seed, this sub-block lists seed-42 main-benchmark values:
  - `MIXED` HistGB AUC: `lens_115` `0.9806` vs E1 `0.9558` (paired `+0.0248`, CI `+0.0227..+0.0267`); `e1_lens_171` `0.9820`.
  - Cross-pipeline HistGB AUC: `lens_115` `0.7446` (`D1_TO_D2`) and `0.8946` (`D2_TO_D1`) vs E1 `0.6384` / `0.6550`.
  - All-object masked experiment: incomplete-band AUC `0.9502 -> 0.9696` (`ALL_MIXED`), `0.7089 -> 0.7249` (`ALL_D1_TO_D2`), `0.8226 -> 0.8821` (`ALL_D2_TO_D1`), at a complete-object cost of at most `0.006` AUC.
  - Pipeline separability remains high (`lens_115` domain AUC `0.9846`), lowest for relative band ratios (`0.7427`) and multi-peak features (`0.8242`).
  - Five-seed robustness (42/101/202/303/404): `lens_115` HistGB `MIXED` `0.9807 ± 0.0002`, `D1_TO_D2` `0.7420 ± 0.0060`, `D2_TO_D1` `0.8965 ± 0.0017`; paired gain over E1 is positive in 5/5 seeds in every setting.
  - CNN + feature rank fusion (`w=0.5`): `MIXED` `0.9902` (`+0.0038` vs CNN, `+0.0096` vs features), `D1_TO_D2` `0.7583` (`+0.0480` / `+0.0137`), but `D2_TO_D1` `0.8049` is worse than features alone (`-0.0897`) because the CNN collapses there (`0.5925`), so a fixed blend is not a safe default.
  - Calibration transfer: source-validation Platt/isotonic fixes in-distribution ECE (`0.0237 -> 0.0051`) but does not transfer across pipelines (ECE `0.1709 -> 0.1862` in `D1_TO_D2`; `0.0554 -> 0.0673` in `D2_TO_D1`), so post-hoc calibration is not a substitute for domain adaptation.
  - Domain-robust feature selection (stability `2*|AUC-0.5|*(1-KS)` fit on MIXED train only) beats random subsets of the same size under shift (`+0.087` AUC at `k=10` in `D2_TO_D1`) but not the full 115-feature model except marginally in `D1_TO_D2` (`0.7493` vs `0.7446` at `k=20`), and is slightly worse than random in-distribution.
  - AdaBN test-time adaptation of the CNN does not rescue cross-pipeline performance: neutral in `MIXED` (`+0.0001` AUC), significantly harmful in `D1_TO_D2` (`-0.0772`, CI `-0.0834..-0.0713`) and `D2_TO_D1` (`-0.0147`, CI `-0.0185..-0.0106`).
  - Controlled background intervention on the frozen feature model: subtracting each band's outer-annulus median changes AUC by `-0.0056` (`MIXED`), `+0.0044` (`D1_TO_D2`), `-0.0022` (`D2_TO_D1`) - significant but small, so background alone does not explain the transfer gap.
  - Definitive uncertainty table (`definitive/DEFINITIVE_RESULTS.md`) and a protocol audit (`PROTOCOL_AUDIT.md`): feature models with five-seed t-intervals, CNN/fusion with bootstrap CIs, no split overlap, and no use of held-out target labels in model fitting. Later transductive diagnostics (target moment matching, AdaBN, TTA) use unlabeled target features/images, and target-test-informed method choices are disclosed in `reports/MODEL_SELECTION_2026-12-24.md`.
  - Per-feature evidence (`feature_evidence/FEATURE_EVIDENCE_REPORT.md`): multi-peak geometry/SED consistency and asymmetry transfer in both directions (median min-transfer `0.597` for multi-peak), while relative band ratios and centroid offsets reverse across pipelines (`0.349`; 32/115 features direction-inconsistent); permutation importance is seed-stable (Spearman `0.944`).
  - Operational evaluation (`operational/OPERATIONAL_REPORT.md`): at the source threshold, target FPR is `0.475` / `0.234` and precision at 5% prevalence is `0.082` / `0.162` (2-12 candidates per lens); a label-free top-1% mode keeps purity high (fusion `1.000` in both directions at 5% and 1% prevalence) but finds only ~2% of lenses.
  - Single-property interventions (`interventions/`): background subtraction, background+noise normalisation, blur σ=1, brightness ×0.5, and upward noise matching. None closes the gap; the largest effect is the flux-rescaling normalisation, and the sign of the others is direction-dependent.
  - External validation (`EXTERNAL_VALIDATION.md`): blocked - no official test release, third simulator, or real data; conclusions stay restricted to `D1`/`D2`.
  - Leakage/grouping audit (`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`): same-ID simsets are unrelated (coordinates, outer-region correlations, background, peaks all like random pairs); a full scan finds a continuous near-duplicate relationship (267,209 strict pairs, 11.2% of objects, a 10,361-object giant component) with no usable grouping threshold, so object-level splits are retained and the limitation is documented (`reports/splits_v3/GROUPING_DECISION.md`). `raw_v2` already kept ID pairs in the same partition.
- 2026-12-23 fingerprint/robustness block (all with tests and reports):
  - **Physics vs. simulator fingerprint** (`reports/physics_vs_fingerprint/`): within-style and overlap-matched lens AUC stay within ~0.03 of the overall AUC for both HistGB and CNN-4, and the style score alone predicts the lens label at chance (0.475-0.489). The simple "models rank by global simulator style" hypothesis is not supported; the pipeline-dependent information is local (32/115 features reverse direction).
  - **Matched-PSF intervention** (`reports/lens_physics_v3/psf_matching/`): D2 is broader than D1 in every band; blurring D1 to match significantly hurts (MIXED D1 `-0.0437`, D2_TO_D1 `-0.1911`) and does not reduce pipeline separability (`0.9845 -> 0.9869`).
  - **Morphology interventions** (`reports/lens_physics_v3/morphology_interventions/`): ranking is rotation invariant (rot90 deltas <=0.0008), strongly sensitive to peak-separation warps, and direction-inconsistent under second-image flux changes.
  - **Target moment matching** (`reports/lens_physics_v3/target_normalization/`): the only target-side transform positive in both transfer directions **for LogReg** (`+0.0092` D1_TO_D2, `+0.0196` D2_TO_D1 AUC); target z-score/robust/quantile transforms hurt. It is transductive, and later testing in the combined pipeline showed that it hurts HistGB (`-0.116` / `-0.140`) because prediction-time rescaling moves objects across learned bin thresholds.
  - **Shift-aware fusion** (`reports/lens_physics_v3/shift_aware_fusion/`): agreement weighting (seed-42 CNN) improves on fixed 0.5 in the worst direction (`0.8049 -> 0.8142`) but not on feature-only (`0.8946`).
  - **Extended invariant features** (`reports/lens_physics_v3/extended_features/`): five new features are neutral (`+0.0002` MIXED, `-0.0058` D1_TO_D2, `+0.0019` D2_TO_D1) - hand-crafted features have saturated.
  - **CNN dihedral TTA** (`reports/lens_physics_v3/cnn_tta/`): per-seed gains for MIXED/D1_TO_D2 and mixed for D2_TO_D1 (seed 42 `+0.0018 / +0.0060 / -0.0049`); 3-seed TTA ensemble reaches `0.9907 / 0.6844 / 0.5691`.
  - **Multi-seed CNN** (`reports/cnn_v3_multiseed/`): three seeds (42/101/202) give `0.9879 ± 0.0013` MIXED (ensemble `0.9901`), `0.6659 ± 0.0440` D1_TO_D2 and `0.5661 ± 0.0264` D2_TO_D1. The single seed was optimistic under shift; the seed ensemble is significantly worse than the luckiest seed in both transfer directions.
  - **Submission writer** (`src/lensed_agn/submission.py`, `scripts/write_submission_v3.py`): schema-agnostic CLI with transforms, clipping, binarisation, required-ID coverage, and constant columns; 16 tests with a fake schema.
- 2026-12-24 five-hour improvement block:
  - **SVM baselines** (`reports/lens_physics_v3/svm/`): linear `0.9323`/`0.5826`/`0.7636`, RBF `0.9688`/`0.7139`/`0.8580` (MIXED/D1_TO_D2/D2_TO_D1). No SVM beats HistGB; RBF on 12k objects is the second-best transfer model.
  - **Domain-randomised feature training** (`reports/lens_physics_v3/domain_randomized_features/`): robust gains on randomised renderings (`+0.02..+0.05`) but significant losses on clean transfer (`-0.003..-0.032`). The real shift is not the randomised nuisance axes.
  - **Near-duplicate grouped sensitivity** (`reports/leakage_sensitivity_v3/`): removing every cross-split near-duplicate group costs only `0.0037`/`0.0021`/`0.0101` AUC, while the removed objects score `0.92-0.999`. Leakage is real but does not drive the conclusions.
  - **Multi-seed TTA + combined pipeline** (`reports/lens_physics_v3/cnn_tta/`, `combined_pipeline/`): TTA is consistently positive for MIXED/D1_TO_D2; agreement fusion of the 3-seed TTA ensemble with the seed-42 feature model gives the best MIXED score (`0.9918`) but no combination beats the plain feature model under shift (fixed 0.5 `0.7438/0.7949`; agreement `0.7347/0.8085` vs feature `0.7446/0.8946`). Target moment matching hurts trees (`-0.116`/`-0.140`) because prediction-time re-scaling moves objects across bin thresholds.

## Next priorities
1. Integrate the official validation set, metric and schema when released; run `scripts/write_submission_v3.py` against the real schema.
2. Finalize and freeze the source-only model/feature selection rule for January in `reports/MODEL_SELECTION_2026-12-24.md`; no target-test-informed model or threshold changes after freezing.
3. Masked self-supervised pretraining across all `199,996` objects, then fine-tune.
4. TENT-style entropy minimisation and Fourier Domain Adaptation for the CNN (AdaBN was tested and rejected).
5. Re-run style decomposition, operational evaluation, and fusion analyses with the 3-seed plain/TTA CNN to close remaining seed-scope gaps (currently seed 42 for those analyses).
6. Domain-randomised feature training was tested on `raw_v3` features: it helps randomised renderings but significantly hurts clean transfer, so it is not a current priority; target moment matching is also not recommended for HistGB (`-0.116`/`-0.140`).

The full plan for the two current objectives (lens finding and a publishable
paper with the challenge team) is in
[`reports/RESEARCH_PLAN_JAN.md`](../reports/RESEARCH_PLAN_JAN.md).

A full evidence map against RQ1–RQ10, including what is supported vs. still
open, is in [`reports/EVIDENCE_SYNTHESIS.md`](../reports/EVIDENCE_SYNTHESIS.md).

## Caveats
- Pixel values are uncalibrated: all brightness/colour statements are relative, never absolute photometry.
- All conclusions are restricted to the two simulated pipelines `D1` and `D2`; no third simulator or real observations are available.
- Plain CNN results are three-seed means ± SD (seeds 42/101/202), and dihedral TTA was evaluated for all three seeds. The combined pipeline uses a 3-seed TTA CNN ensemble with a seed-42 feature model; fixed-weight fusion, shift-aware fusion, operational evaluation, and the style decomposition use seed-42 predictions. Feature-model results are five-seed means unless labeled seed 42.
- The official challenge description is now documented in [`reports/CHALLENGE_CONTEXT.md`](../reports/CHALLENGE_CONTEXT.md), but the scoring metric, test set, and submission schema are still unpublished.
- Cross-pipeline AUC stays well below in-distribution AUC; the models are not deployable across domains yet.
