# CURRENT STATUS

**Last updated:** 2026-12-22
**Current phase:** `raw_v3` Physics-Informed Multi-Band Features Complete (`lens_115` HistGB `MIXED` AUC `0.9807`, `D1_TO_D2` `0.7446`, `D2_TO_D1` `0.8946`)
**Latest dataset version:** `raw_v3` (`data/raw/all_data`, `901,298` FITS files / `199,996` objects / `119,049` complete 5-band objects)
**Current Git branch:** `main`

## Completed
- Phases 1–10: Dataset audit, manifest/splits/EDA, classical baselines, domain-shift diagnostics, feature-group ablation, image interventions, paired bootstrap, and CORAL.
- Phase 11: Improved 5-Band CNN (`CNN-4`: `0.9601 ± 0.0042` `MIXED` AUC on `raw_v2`).
- Phase 11D: Domain-Adversarial 5-Band CNN (`DANN`, $\lambda_{\text{grl}}=0.25$) on `raw_v2`.
- `raw_v3` audit, manifest, HDF5 conversion, splits, E1/CNN baselines, and domain-shift diagnostics (E1 pipeline AUC `0.9600`; CNN-4 embedding `0.9993`).
- `raw_v3` physics-informed multi-band features (115 features) plus masked extraction for all `80,947` incomplete-band objects, all-object splits, and the lens benchmark/ablations (see [`LENS_PHYSICS_REPORT.md`](../reports/lens_physics_v3/LENS_PHYSICS_REPORT.md)):
  - `MIXED` HistGB AUC: `lens_115` `0.9807` vs E1 `0.9558` (paired `+0.0248`, CI `+0.0227..+0.0267`); `e1_lens_171` `0.9820`.
  - Cross-pipeline HistGB AUC: `lens_115` `0.7446` (`D1_TO_D2`) and `0.8946` (`D2_TO_D1`) vs E1 `0.6384` / `0.6550`.
  - All-object masked experiment: incomplete-band AUC `0.9502 -> 0.9696` (`ALL_MIXED`), `0.7089 -> 0.7249` (`ALL_D1_TO_D2`), `0.8226 -> 0.8821` (`ALL_D2_TO_D1`), at a complete-object cost of at most `0.006` AUC.
  - Pipeline separability remains high (`lens_115` domain AUC `0.9846`), lowest for relative band ratios (`0.7427`) and multi-peak features (`0.8242`).
  - Five-seed robustness (42/101/202/303/404): `lens_115` HistGB `MIXED` `0.9807 ± 0.0002`, `D1_TO_D2` `0.7420 ± 0.0060`, `D2_TO_D1` `0.8965 ± 0.0017`; paired gain over E1 is positive in 5/5 seeds in every setting.
  - CNN + feature rank fusion (`w=0.5`): `MIXED` `0.9902` (`+0.0038` vs CNN, `+0.0096` vs features), `D1_TO_D2` `0.7583` (`+0.0480` / `+0.0137`), but `D2_TO_D1` `0.8049` is worse than features alone (`-0.0897`) because the CNN collapses there (`0.5925`), so a fixed blend is not a safe default.
  - Calibration transfer: source-validation Platt/isotonic fixes in-distribution ECE (`0.0237 -> 0.0051`) but does not transfer across pipelines (ECE `0.1709 -> 0.1862` in `D1_TO_D2`; `0.0554 -> 0.0673` in `D2_TO_D1`), so post-hoc calibration is not a substitute for domain adaptation.
  - Domain-robust feature selection (stability `2*|AUC-0.5|*(1-KS)` fit on MIXED train only) beats random subsets of the same size under shift (`+0.087` AUC at `k=10` in `D2_TO_D1`) but not the full 115-feature model except marginally in `D1_TO_D2` (`0.7493` vs `0.7446` at `k=20`), and is slightly worse than random in-distribution.
  - AdaBN test-time adaptation of the CNN does not rescue cross-pipeline performance: neutral in `MIXED` (`+0.0001` AUC), significantly harmful in `D1_TO_D2` (`-0.0772`, CI `-0.0834..-0.0713`) and `D2_TO_D1` (`-0.0147`, CI `-0.0185..-0.0106`).
  - Controlled background intervention on the frozen feature model: subtracting each band's outer-annulus median changes AUC by `-0.0056` (`MIXED`), `+0.0044` (`D1_TO_D2`), `-0.0022` (`D2_TO_D1`) - significant but small, so background alone does not explain the transfer gap.
  - Definitive uncertainty table (`definitive/DEFINITIVE_RESULTS.md`) and a protocol audit (`PROTOCOL_AUDIT.md`): feature models with five-seed t-intervals, CNN/fusion with bootstrap CIs, no split overlap, and no use of held-out target labels in any fitting step.
  - Per-feature evidence (`feature_evidence/FEATURE_EVIDENCE_REPORT.md`): multi-peak geometry/SED consistency and asymmetry transfer in both directions (median min-transfer `0.597` for multi-peak), while relative band ratios and centroid offsets reverse across pipelines (`0.349`; 32/115 features direction-inconsistent); permutation importance is seed-stable (Spearman `0.944`).
  - Operational evaluation (`operational/OPERATIONAL_REPORT.md`): at the source threshold, target FPR is `0.475` / `0.234` and precision at 5% prevalence is `0.082` / `0.162` (2-12 candidates per lens); a label-free top-1% mode keeps purity high (fusion `1.000` in both directions at 5% and 1% prevalence) but finds only ~2% of lenses.
  - Single-property interventions (`interventions/`): background subtraction, background+noise normalisation, blur σ=1, brightness ×0.5, and upward noise matching. None closes the gap; the largest effect is the flux-rescaling normalisation, and the sign of the others is direction-dependent.
  - External validation (`EXTERNAL_VALIDATION.md`): blocked - no official test release, third simulator, or real data; conclusions stay restricted to `D1`/`D2`.
  - Leakage/grouping audit (`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`): same-ID simsets are unrelated (coordinates, outer-region correlations, background, peaks all like random pairs); a full scan finds a continuous near-duplicate relationship (267,209 strict pairs, 11.2% of objects, a 10,361-object giant component) with no usable grouping threshold, so object-level splits are retained and the limitation is documented (`reports/splits_v3/GROUPING_DECISION.md`). `raw_v2` already kept ID pairs in the same partition.

## Next priorities
1. Submission writer CLI and official-validation integration when the test set and metric are released.
2. Shift-aware fusion of physics-informed features with the CNN (fixed equal weights were unsafe in `D2_TO_D1`).
3. Masked self-supervised pretraining across all `199,996` objects.
4. TENT-style entropy minimisation and Fourier Domain Adaptation for the CNN (AdaBN was tested and rejected).
5. Multi-seed CNN retraining, which needs several GPU-hours and was not run in this phase.

The full plan for the two current objectives (lens finding and a publishable
paper with the challenge team) is in
[`reports/RESEARCH_PLAN_JAN.md`](../reports/RESEARCH_PLAN_JAN.md).

A full evidence map against RQ1–RQ10, including what is supported vs. still
open, is in [`reports/EVIDENCE_SYNTHESIS.md`](../reports/EVIDENCE_SYNTHESIS.md).

## Caveats
- Pixel values are uncalibrated: all brightness/colour statements are relative, never absolute photometry.
- All conclusions are restricted to the two simulated pipelines `D1` and `D2`; no third simulator or real observations are available.
- CNN results are a single seed (`42`); feature-model results are five-seed means.
- The official challenge description is now documented in [`reports/CHALLENGE_CONTEXT.md`](../reports/CHALLENGE_CONTEXT.md), but the scoring metric, test set, and submission schema are still unpublished.
- Cross-pipeline AUC stays well below in-distribution AUC; the models are not deployable across domains yet.
