# Lensed AGN Detection — Simulation Domain Shift Study

Research repository for detecting gravitationally lensed active galactic nuclei (AGN) in five-band (`g, r, i, z, y`) simulated astronomical FITS cutouts from the **AGN Lensing Static Search Challenge** ([agnchallenge.cbpf.br](https://agnchallenge.cbpf.br/)), with a focus on diagnosing and mitigating simulation-induced domain shift between **SLSim (`D1`)** and **SIMCT (`D2`)**.

---

## Project Status (`raw_v2` Revised Dataset)

> **Note:** Previous E1–E8A results were obtained on the earlier `v1` dataset and are preserved for historical reference. Current work is proceeding systematically on the revised `raw_v2` dataset.

| Phase | Status | Summary & Key Artifact |
|---|---|---|
| **Phase 1: Dataset Audit (`raw_v2`)** | Complete | 20,000 FITS files = 4,000 complete 5-band objects (`1,000` each in `D1_L`, `D1_N`, `D2_L`, `D2_N`). [`INITIAL_DATASET_AUDIT.md`](reports/dataset_audit/INITIAL_DATASET_AUDIT.md) |
| **Phase 2: Manifest, Splits & EDA (`raw_v2`)** | Complete | Object-level manifest, deterministic `70/15/15` stratified splits (`MIXED`, `D1_TO_D2`, `D2_TO_D1`), and descriptive EDA. [`PHASE_2_EDA_REPORT.md`](reports/eda_v2/PHASE_2_EDA_REPORT.md) |
| **Phase 4: Classical ML & CNN Baselines (`raw_v2`)** | Complete | HistGB (`0.923` MIXED AUC), LogReg (`0.727`/`0.705` cross-pipeline AUC), 5-Band CNN (`0.867` MIXED AUC). [`BASELINE_REPORT.md`](reports/baseline_v2/BASELINE_REPORT.md), [`CNN_BASELINE_REPORT.md`](reports/cnn_v2/CNN_BASELINE_REPORT.md) |
| **Phase 6: Domain-Shift Diagnostics (`raw_v2`)** | Complete | Pipeline classifier (`0.9935` test AUC; `0.9936` lens, `0.9946` non-lens); `background_noise` & `brightness_intensity` dominate. [`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v2/DOMAIN_SHIFT_REPORT.md) |
| **Phase 7: Feature-Group Ablation (`raw_v2`)** | Complete | Asymmetric transfer: `all_features` best for `D1_TO_D2` (`0.702`), `only_background_noise` best for `D2_TO_D1` (`0.711`). [`FEATURE_ABLATION_REPORT.md`](reports/feature_ablation_v2/FEATURE_ABLATION_REPORT.md) |
| **Phase 8: Image Interventions (`raw_v2`)** | Complete | Background/noise normalization reduces pipeline AUC (`0.994->0.975`) with asymmetric transfer (`D2_TO_D1` `+0.057`, `D1_TO_D2` `-0.068`). [`IMAGE_INTERVENTION_REPORT.md`](reports/image_interventions_v2/IMAGE_INTERVENTION_REPORT.md) |
| **Phase 9: Transformation Impact (`raw_v2`)** | Complete | 2,000-resample paired bootstrap confirms significant asymmetric transfer under noise normalization (`D1_TO_D2` `-0.068`, `D2_TO_D1` `+0.057`). [`TRANSFORMATION_IMPACT_REPORT.md`](reports/transformation_impact_v2/TRANSFORMATION_IMPACT_REPORT.md) |
| **Phase 10–11: Final Selection & Write-up** | Upcoming | Final model selection, challenge submission, and research archive. |

---

## Dataset & Leakage Safeguards

- **Composition (`raw_v2`):** `4,000` objects (`2,000` `D1`/SLSim, `2,000` `D2`/SIMCT), balanced `50/50` between lenses (`L = 1`) and non-lenses (`N = 0`). Every object has five `41 x 41` (`float64`) FITS images (`g, r, i, z, y`).
- **Object-level splitting:** All five bands of an `object_id` remain in the same partition (`train` / `val` / `test`).
- **No metadata leakage:** `object_id`, filenames, `RA_OBJ`, `DEC_OBJ`, `XCEN`/`YCEN` (`D1`-only), `EXTEND` (`D2`-only), and `pipeline_name` are strictly excluded from lens-classification features.
- **Unverified calibration:** FITS headers do not provide photometric zero-points, `BUNIT`, PSF FWHM, or pixel scale; pixel values are treated as uncalibrated image intensities.

---

## Repository Structure

```text
agn-detection/
├── README.md                  # Project overview and reproducible workflow
├── CURRENT_STATUS.md          # Current phase, priorities, and caveats
├── EXPERIMENT_LOG.md          # Chronological experiment and milestone log
├── PROJECT_PLAN.md            # Master 11-phase research checklist
├── AGENT_INSTRUCTIONS.md      # Coding, documentation, and scientific guardrails
├── RESEARCH_QUESTIONS.md      # Primary & supporting research questions (RQ1–RQ10)
├── src/lensed_agn/            # Core reusable Python package
├── scripts/                   # Standalone v2 audit, manifest, split, and EDA scripts
├── tests/                     # Automated unit & integration tests (pytest)
├── data/                      # Gitignored raw, interim, and processed data
├── reports/
│   ├── dataset_audit/         # Phase 1 raw_v2 audit report & JSON summary
│   └── eda_v2/                # Phase 2 EDA report, tables, and figures
└── experiments/               # Historical v1 experiments (E4–E8A)
```

---

## Setup & Reproducible Commands

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

### Re-running Phase 1 & Phase 2 (`raw_v2`)

```powershell
python scripts\inspect_raw_v2.py
python scripts\build_manifest_v2.py
python scripts\create_splits_v2.py
python scripts\run_eda_v2.py
```
