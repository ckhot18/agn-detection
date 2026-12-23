# Domain-Randomised Feature Training

**Date:** 2026-12-24
**Randomisation:** [`src/lensed_agn/domain_randomization.py`](../../../src/lensed_agn/domain_randomization.py), [`scripts/extract_lens_features_dr_v3.py`](../../../scripts/extract_lens_features_dr_v3.py)
**Comparison:** [`scripts/train_lens_dr_v3.py`](../../../scripts/train_lens_dr_v3.py)
**Tests:** 6 (randomisation) + 5 (comparison), all passed
**Artifacts:** `dr_summary.csv`, `dr_paired_deltas.csv`, `dr_results.json`
**Extraction:** 119,049 objects in 219 s.

## 1. Question

Every post-hoc alignment method failed, so the next attempt changes the
training data instead: randomise the rendering nuisance axes (per-band PSF blur
up to 1.5 px, flux scale, background offset, noise contrast, extra noise) while
leaving lens morphology untouched. Does a model trained this way transfer
better?

Three conditions, same HistGB configuration:

- `base`: frozen 115 features,
- `dr_only`: features from randomised images,
- `base_plus_dr`: clean and randomised training rows concatenated.

Each is evaluated on the clean test rendering and on the randomised test
rendering. 500 bootstrap resamples.

## 2. Results (ROC-AUC)

| Setting | Rendering | base | dr_only | base_plus_dr |
|---|---|---|---|---|
| MIXED | clean | **0.9806** | 0.9703 | 0.9780 |
| MIXED | randomised | 0.9245 | **0.9736** | 0.9721 |
| D1_TO_D2 | clean | **0.7446** | 0.7128 | 0.7328 |
| D1_TO_D2 | randomised | 0.6930 | **0.7244** | 0.7323 |
| D2_TO_D1 | clean | **0.8946** | 0.8627 | 0.8726 |
| D2_TO_D1 | randomised | 0.8379 | 0.8591 | 0.8510 |

Paired deltas versus `base` (all 95% CIs exclude zero unless noted):

- On the **randomised** rendering: `+0.021..+0.049` AUC, `+0.014..+0.050` AP -
  consistent and significant in every setting.
- On the **clean** rendering: `-0.010..-0.032` AUC for `dr_only` and
  `-0.003..-0.022` for `base_plus_dr` - consistently and significantly *worse*.

## 3. Interpretation

Randomised training does exactly what it promises on the distribution it was
trained for: it is far more robust when the test images are randomised. It does
**not** improve transfer to the actual other simulator; on clean images it
loses 0.01-0.03 AUC. Two readings matter:

1. The D1-vs-D2 difference is not dominated by the nuisance axes randomised
   here (blur, flux scale, background, noise contrast) - consistent with the
   matched-PSF and single-property intervention results.
2. Randomised augmentation buys invariance to the augmentation family, not to
   the real domain shift. Reporting only the randomised-rendering column would
   have been circular; both renderings are shown.

## 4. Limitations

- The randomised test rendering comes from the same augmentation family as the
  training data, so its gain is partly by construction.
- One augmentation recipe and one seed for the randomisation; different ranges
  could behave differently.
- HistGB only; the CNN was not trained with this augmentation in this run.
- The randomised table is a second rendering of the same objects, so
  `base_plus_dr` doubles the training rows but not the number of objects.
