# External Validation Status

**Date:** 2026-12-23.  This note records what independent validation exists, what
does not, and what would count as evidence if it became available.

## What is available now

| Check | Independence | Status |
|---|---|---|
| Frozen held-out test splits (`splits_v3.json`) | Objects never used in training; same simulation population | Done for every model |
| Cross-pipeline tests (`D1_TO_D2`, `D2_TO_D1`) | Different simulator than training | Done for every model |
| Five-seed robustness | Same population, different model seed | Done for feature models |
| Masked incomplete-band objects | Objects excluded from complete-object training | Done (`ALL_*` experiment) |
| Official challenge test set | Truly external | **Not released** |
| Third simulation pipeline | Truly external | **Not available** |
| Real telescope data | Truly external | **Not available** |

The cross-pipeline results are the strongest external check currently possible,
and they are not truly independent: both pipelines come from the same challenge
data generation effort, and the models were designed while looking at these two
domains.  The masked-object experiment is the only check on a population that
the complete-object models never saw during training.

## Why the remaining avenues are blocked

- **Official test set:** the challenge material says the test set "will be
  generated soon", and its filenames will contain no label information.  No
  local copy exists.
- **Independent simulation:** generating new LSST-like cutouts would need the
  SLSim/SIMCT pipelines or a comparable simulator, neither of which is
  available in this environment (and would not be independent of the same
  physics assumptions).
- **Observational data:** no labelled lensed-AGN sample with matching bands and
  pixel scale is available offline.

## What would change the conclusions

1. A third simulator with a different noise/PSF model: if the feature-group
   ordering (`multi_peak` > `shape` > `brightness`/`background`) held there, the
   transfer argument would be externally supported.
2. A real lens sample: if achromatic multi-peak features stayed predictive, the
   physical interpretation would be supported rather than suggested.
3. The official challenge validation/test set with a published metric: the
   only way to state a leaderboard-level claim.

Until then every result is restricted to `D1`/`D2`, as stated in the README, the
report, and the evidence synthesis.
