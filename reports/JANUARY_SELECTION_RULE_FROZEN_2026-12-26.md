# Frozen Source-Only Selection Rule for the January Test Set

**Frozen:** 2026-12-26, before January test data or labels were available.

**Machine-readable config:** [`january_selection_freeze_2026-12-26.json`](january_selection_freeze_2026-12-26.json)

This freezes the proposed rule in
[`MODEL_SELECTION_2026-12-24.md`](MODEL_SELECTION_2026-12-24.md) §3 into a
concrete config. It does not alter any saved result or turn retrospective
findings into confirmatory ones.

## Candidate pool

All candidates are five-seed HistGB probability averages (seeds 42, 101, 202,
303, 404), using only pixel-derived features:

1. `hist_gb_lens_115_5seed_mean` — `lens_115` (115 features), complete objects.
2. `hist_gb_lens_physics_core_5seed_mean` — `lens_physics_core` (90 features),
   complete objects.
3. `hist_gb_lens_115_combined_masked_5seed_mean` — `lens_115` trained with
   native HistGB NaN handling on all-object `splits_v3_all.json`; eligible only
   if released test inputs contain any missing-band object, judged from band
   availability alone.

CNN/TTA/fusion, v4 features, verifier, ensemble, v4 masked-band, and SSL
variants are excluded from the default January choice because their design or
evaluation was post-hoc/target-test-informed. They remain exploratory.

## Selection rule

Using source-validation labels only, compute ROC-AUC on D1 validation and D2
validation rows (all-object validation rows for the masked candidate):

- **Primary:** maximize the worst-pipeline source-validation ROC-AUC.
- **Tie-breaks:** higher `MIXED` source-validation ROC-AUC, then fewer
  features, then lexicographic candidate ID.
- **No per-direction switching:** choose one candidate; do not change feature
  sets after seeing which target is presented.
- **No target fitting:** no target moment matching, AdaBN, CORAL/DANN,
  transductive scaling, or post-test threshold/model changes.

## Decision policy

- Submit the five-seed mean predicted probability as the primary score.
- If a binary decision is required, use the selected candidate's threshold at
  the 1% false-positive-rate operating point on pooled source-validation
  predictions (source labels only). Do not reuse a source-F1 threshold.
- If a candidate-retrieval budget is requested, use a label-free top-1% score
  quantile.

Results from the selected candidate on the official January test set under
this unchanged rule are confirmatory; all v4/verifier/fusion/masked-band/SSL
and target-test-guided results remain exploratory. This rule has not yet been
prospectively validated because the January test data are not available.
