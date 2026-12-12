# Lensed AGN Detection

Research code for detecting simulated gravitationally lensed active galactic
nuclei (AGN) in five-band LSST-like FITS cutouts. One `g,r,i,z,y` cutout set is
one astronomical object; the task is binary classification of lensed AGN and
non-lens contaminants.

## Research status

This is a scientific baseline project, not a claim of real-observation or
competition-ready performance.

| Stage | Status | Main finding |
|---|---|---|
| E1 | Complete | 56 background-relative, morphology, and peak-geometry features per object. |
| E2 | Complete | Extra Trees mixed-domain baseline: ROC-AUC 0.940, AP 0.921. |
| E3 | Complete | Gradient Boosting mixed-domain baseline: ROC-AUC 0.951, AP 0.937. |
| E4 | Complete | Cross-pipeline transfer fails: target ROC-AUC 0.417-0.500. |
| E5 | Complete | Brightness/intensity is the most promising isolated group, still exploratory. |
| E6 | Complete | No consistently robust cross-domain band winner. |
| E7A | Complete | Brightness decomposition identifies exploratory transfer signal, without target-domain tuning. |
| E7B | Complete | Pipeline signatures remain strong within both lens and non-lens subsets. |
| E7C | POC complete | Astronomy-aware candidate detection is documented and tested on 100 objects; no classifier has been trained. |

The critical result is E4: E1 features predict simulation pipeline identity at
ROC-AUC about 0.987, while lens classification transfers at roughly chance
level between SLSim and SIMCT. Mixed-domain random-split scores must therefore
not be interpreted as evidence of cross-pipeline generalisation.

## Dataset and safeguards

The local small dataset contains 4,000 objects: 2,000 SLSim and 2,000 SIMCT;
each pipeline is balanced between lenses and non-lenses. Every object has five
41 x 41 FITS images. Raw data is intentionally ignored by Git.

- All five bands of an object remain in one split.
- Object IDs, filenames, labels, and pipeline names are never model features.
- E1 has an explicit 56-column allow-list and finite-value checks.
- E4-E6 reuse persisted E4 split manifests.
- FITS headers do not supply verified photometric calibration, PSF, or usable
  astrometric-registration metadata: features are not
  called calibrated fluxes, magnitudes, or colours.

## Feature terminology

Historical E1 names are retained for reproducibility:

- `background`: finite-pixel median, not verified sky background.
- `noise_mad`: robust image scatter, not a calibrated noise map.
- central apertures: fixed-pixel residual sums, not calibrated photometry.
- `radial_rms`: positive-residual second-moment size, not a radial profile.
- peak count: thresholded local maxima, not an astronomical source catalogue.
- `stack_peak_snr`: mean standardised residual, not conventional combined S/N.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
```

## Reproducible workflows

Historical v1 artefacts are preserved. Versioned scripts default to new `*_v2`
paths and refuse to overwrite existing outputs.

```powershell
.venv\Scripts\python scripts\extract_e1_features.py
.venv\Scripts\python scripts\train_e2_baseline.py
.venv\Scripts\python scripts\train_e3_gradient_boosting.py

# Recreate v1 algorithms only into a new directory.
.venv\Scripts\python scripts\reproduce_v1_baselines.py --output-dir path\to\new_directory
```

## Repository layout

```text
src/lensed_agn/    Features, manifests, schemas, splits, and provenance
scripts/           E1 extraction, E2/E3 training, and v1 reproduction
tests/             Synthetic tests; no challenge dataset required
data/              Ignored raw, interim, and processed data
models/            Ignored trained model artefacts
reports/           Audits, diagnostics, and baseline records
experiments/       E4-E7C runners, reports, and generated outputs
```

## Key reports

- [Baseline hardening audit](reports/audits/BASELINE_HARDENING_REPORT.md)
- [Independent E1-E3 audit](reports/E1_E2_E3_AUDIT.md)
- [E4 cross-pipeline report](experiments/E4_cross_domain/EXPERIMENT_REPORT.md)
- [E5 feature-group report](experiments/E5_feature_ablation/EXPERIMENT_REPORT.md)
- [E6 band-ablation report](experiments/E6_band_ablation/EXPERIMENT_REPORT.md)
- [E7C feature methodology](experiments/E7C_astronomy_aware_features/FEATURE_DEFINITION_AND_METHODOLOGY.md)
- [E7C proof-of-concept report](experiments/E7C_astronomy_aware_features/POC_REPORT.md)

## Next research priority

Do not optimise mixed-domain ROC-AUC first. Test preregistered, physically
motivated reduced representations—such as brightness-only or selected-band
subsets—with uncertainty intervals on fixed E4 partitions before considering
domain adaptation, new feature extractors, or CNN models.
