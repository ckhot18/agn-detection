# Lensed AGN Detection under Simulation Domain Shift

A reproducible study of lensed-AGN classification in five-band LSST-like cutouts. The data are simulated by two pipelines: SLSim (`D1`) and SIMCT (`D2`). The project measures how the two simulations differ, how models fail when transferred between them, and which signals transfer.

This repository accompanies the [Lensed AGN Static Search Challenge](reports/CHALLENGE_CONTEXT.md). All models use pixel data only. Filenames, object IDs, pipeline identity, and metadata are never model inputs.

## Dataset

| Item | Value |
|---|---|
| Objects | 199,996 |
| Complete five-band objects | 119,049 |
| Objects missing at least one band | 80,947 |
| Bands | `g r i z y` |
| Pipelines | SLSim (`D1`), SIMCT (`D2`) |
| Labels | Lensed AGN (1) / contaminant (0) |

Splits are object-level, frozen, and stratified by pipeline and class. Three protocols are used: `MIXED`, `D1_TO_D2`, and `D2_TO_D1`.

## Methods

- **E1 features (56)**: historical baseline. Absolute brightness, background/noise, and crude shape per band.
- **Physics-informed features (115)**: calibration-free measurements. Normalised shape and morphology, relative multi-band ratios, and achromatic multi-peak consistency.
- **Physics core (90)**: the transfer-oriented subset. Excludes absolute brightness and background/noise.
- **Models**: Logistic Regression, Extra Trees, HistGradientBoosting, a five-band CNN (`CNN-4`), and rank fusion of the CNN with the feature model.
- **Uncertainty**: stratified bootstrap intervals and paired bootstrap deltas. Feature models are also evaluated across five seeds.

## Key Results

HistGradientBoosting unless noted. `MIXED` is in-distribution. The other columns train on one pipeline and test on the other.

| Model | MIXED | D1_TO_D2 | D2_TO_D1 |
|---|---|---|---|
| E1 features (56) | 0.9558 | 0.6384 | 0.6550 |
| Physics-informed (115) | 0.9807 ± 0.0002 | 0.7446 | 0.8946 ± 0.0017 |
| Physics core (90) | 0.9794 | **0.7627** | 0.8782 |
| CNN-4 (3-seed mean) | **0.9879 ± 0.0013** | 0.6659 ± 0.0440 | 0.5661 ± 0.0264 |
| CNN + physics fusion (seed 42) | **0.9902** | **0.7583** | 0.8049 |

Additional findings:

- Physics-informed features improve over E1 by +0.0248 (`MIXED`), +0.106 (`D1_TO_D2`), and +0.240 (`D2_TO_D1`) in paired AUC. All intervals exclude zero.
- Masked features raise incomplete-band AUC from 0.9502 to 0.9696 (`ALL_MIXED`). The cost on complete objects is at most 0.006 AUC.
- Multi-peak features are the most transferable group (median two-direction transfer 0.597). Relative band ratios are the least (0.349).
- No tested mitigation closes the transfer gap: CORAL, DANN, AdaBN, post-hoc calibration, and stability-based feature selection all fail to improve cross-pipeline performance.
- The simulation family is highly self-similar. Numeric IDs do not pair related cutouts, but a full scan finds 267,209 strict near-duplicate pairs (11.2% of objects) with no usable grouping threshold. Object-level splits are retained, and independent-field generalisation is not claimed. See [`GROUPING_DECISION.md`](reports/splits_v3/GROUPING_DECISION.md).
- The global simulator-style axis does not explain lens detection: within-style and overlap-matched AUC stay within ~0.03 of the overall AUC, and a style score alone predicts the lens label at chance. The pipeline-dependent information is local and feature-specific. See [`physics_vs_fingerprint/`](reports/physics_vs_fingerprint/).
- No single-property intervention closes the transfer gap. Matched-PSF blurring significantly hurts AUC and leaves pipeline separability unchanged; rotation of the cutouts leaves the ranking unchanged; second-image flux changes have direction-inconsistent effects.
- Target moment matching is the only adaptation positive in both transfer directions (+0.009 `D1_TO_D2`, +0.020 `D2_TO_D1` AUC for logistic regression); five additional invariant features and dihedral CNN TTA are neutral-to-mixed. A schema-agnostic submission writer is ready for the January schema.
- Multi-seed CNN (3 seeds): 0.9879 ± 0.0013 (`MIXED`), 0.6659 ± 0.0440 (`D1_TO_D2`), 0.5661 ± 0.0264 (`D2_TO_D1`). The single seed was optimistic under shift; the seed ensemble helps only in-distribution.
- SVM baselines do not beat the boosted trees (best RBF 0.9688 / 0.7139 / 0.8580). Domain-randomised training helps only on randomised renderings. Removing all cross-split near-duplicate groups costs at most 0.010 AUC. The best in-distribution model is agreement fusion of the TTA ensemble with the feature model (0.9918), but under shift the plain feature model remains the best (0.7446 / 0.8946).

## Repository Layout

```text
agn-detection/
├── README.md
├── docs/                     # Project documentation (status, log, plan, handbooks)
├── src/lensed_agn/           # Reusable package (features, evaluation, CNN, data)
├── scripts/                  # Reproducible experiment entry points
├── tests/                    # Unit and integration tests (259 passing)
├── reports/                  # Scientific reports and machine-readable results
├── experiments/              # Saved predictions and small model artifacts
├── notebooks/                # Exploratory notebooks
└── data/                     # Raw, interim, and processed data (gitignored)
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

For the CNN scripts, install PyTorch for your hardware (CPU or the CUDA build matching your driver) from <https://pytorch.org>; it is not pinned in the lock because the right wheel depends on the GPU. `scikit-learn==1.8.0` is pinned in the lock because the saved model artifacts were pickled with it (newer versions fail to unpickle them).

## Reproducing the Results

```powershell
python -m pytest -q                                             # full test suite
python scripts/train_lens_models_v3.py --n-boot 1000            # main benchmark + ablations
python scripts/train_lens_multiseed_v3.py --seeds 42 101 202 303 404 --n-boot 1000
python scripts/train_lens_incomplete_v3.py --seeds 42 --n-boot 1000
python scripts/run_lens_domain_v3.py --n-boot 1000              # pipeline separability
python scripts/ensemble_lens_cnn_v3.py --n-boot 1000            # CNN + feature fusion
python scripts/calibrate_lens_v3.py                             # calibration transfer
python scripts/select_robust_features_v3.py                     # robust feature selection
python scripts/adapt_cnn_v3.py --n-boot 1000                    # AdaBN test-time adaptation
python scripts/run_image_interventions_v3.py --n-boot 1000     # single-property interventions
python scripts/band_ablation_v3.py                              # leave-one-band-out ablation
python scripts/feature_evidence_v3.py                           # per-feature evidence
python scripts/operational_evaluation_v3.py                     # prevalence-aware operations
python scripts/assemble_definitive_results_v3.py                # definitive uncertainty table
python scripts/physics_vs_fingerprint_v3.py                     # style vs. lens-signal decomposition
python scripts/run_psf_matching_v3.py --n-boot 1000             # matched-PSF intervention
python scripts/run_morphology_interventions_v3.py --n-boot 1000 # morphology interventions
python scripts/target_normalization_v3.py --n-boot 1000         # label-free target adaptation
python scripts/shift_aware_fusion_v3.py --n-boot 1000           # agreement-weighted fusion
python scripts/extract_lens_features_v2.py                      # five extended invariant features
python scripts/train_lens_extended_v3.py --n-boot 1000          # 115 vs. 120 features
python scripts/evaluate_cnn_tta_v3.py --n-boot 1000             # CNN dihedral TTA
python scripts/train_cnn_v3.py --configs cnn4 --seeds 42 101 202 --num-workers 4
python scripts/aggregate_cnn_multiseed_v3.py --n-boot 1000      # multi-seed CNN summary
python scripts/write_submission_v3.py --predictions <preds> --out submissions/submission.csv
```

## Documentation

| Document | Purpose |
|---|---|
| [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) | Current phase, priorities, and caveats |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Chronological experiment log |
| [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) | Project overview |
| [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) | Master research checklist |
| [`docs/RESEARCH_QUESTIONS.md`](docs/RESEARCH_QUESTIONS.md) | Research questions RQ1-RQ10 |
| [`docs/REPOSITORY_GUIDE.md`](docs/REPOSITORY_GUIDE.md) | Repository guide |
| [`reports/EVIDENCE_SYNTHESIS.md`](reports/EVIDENCE_SYNTHESIS.md) | Evidence mapped to RQ1-RQ10 |
| [`reports/RESEARCH_PLAN_JAN.md`](reports/RESEARCH_PLAN_JAN.md) | Plan until the January test set |
| [`reports/CHALLENGE_CONTEXT.md`](reports/CHALLENGE_CONTEXT.md) | Official challenge context |
| [`reports/README.md`](reports/README.md) | Index of all scientific reports |

## Evaluation Protocol and Claim Boundaries

- Splits are frozen and object-level. No object appears in two splits of one setting.
- The simulation family is highly self-similar: a full scan finds near-duplicate images across unrelated IDs with no usable grouping threshold. In-distribution scores therefore measure performance within this simulation family, not generalisation to independent fields. See [`reports/splits_v3/GROUPING_DECISION.md`](reports/splits_v3/GROUPING_DECISION.md).
- All preprocessing, imputation, thresholds, and feature selection are fitted on training or validation data only. See [`reports/lens_physics_v3/PROTOCOL_AUDIT.md`](reports/lens_physics_v3/PROTOCOL_AUDIT.md).
- Test splits are balanced (about 50% lenses). Precision-like metrics are therefore reported per assumed prevalence. AUC and recall at a fixed false-positive rate are prevalence-independent.
- Pixel values are uncalibrated. All brightness and colour statements are relative. No absolute photometry is claimed.
- All conclusions are restricted to the two simulated pipelines `D1` and `D2`. No third simulator, real observations, or official test set is available locally.
- CNN results are three-seed means ± SD for the plain CNN (seeds 42/101/202); TTA and fusion results remain seed 42. Feature-model results are five-seed means.
