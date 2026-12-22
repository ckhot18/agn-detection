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
| CNN-4 | **0.9864** | 0.7103 | 0.5925 |
| CNN + physics fusion | **0.9902** | **0.7583** | 0.8049 |

Additional findings:

- Physics-informed features improve over E1 by +0.0248 (`MIXED`), +0.106 (`D1_TO_D2`), and +0.240 (`D2_TO_D1`) in paired AUC. All intervals exclude zero.
- Masked features raise incomplete-band AUC from 0.9502 to 0.9696 (`ALL_MIXED`). The cost on complete objects is at most 0.006 AUC.
- Multi-peak features are the most transferable group (median two-direction transfer 0.597). Relative band ratios are the least (0.349).
- No tested mitigation closes the transfer gap: CORAL, DANN, AdaBN, post-hoc calibration, and stability-based feature selection all fail to improve cross-pipeline performance.
- The simulation family is highly self-similar. Numeric IDs do not pair related cutouts, but a full scan finds 267,209 strict near-duplicate pairs (11.2% of objects) with no usable grouping threshold. Object-level splits are retained, and independent-field generalisation is not claimed. See [`GROUPING_DECISION.md`](reports/splits_v3/GROUPING_DECISION.md).

## Repository Layout

```text
agn-detection/
├── README.md
├── docs/                     # Project documentation (status, log, plan, handbooks)
├── src/lensed_agn/           # Reusable package (features, evaluation, CNN, data)
├── scripts/                  # Reproducible experiment entry points
├── tests/                    # Unit and integration tests (124 passing)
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
- CNN results are single-seed. Feature-model results are five-seed means.
