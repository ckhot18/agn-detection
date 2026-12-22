# Lensed AGN Detection — Simulation Domain Shift Study

Research repository for detecting gravitationally lensed active galactic nuclei (AGN) in five-band (`g, r, i, z, y`) simulated astronomical FITS cutouts from the **AGN Lensing Static Search Challenge** ([agnchallenge.cbpf.br](https://agnchallenge.cbpf.br/)), with a focus on diagnosing and mitigating simulation-induced domain shift between **SLSim (`D1`)** and **SIMCT (`D2`)**.

---

## Project Status (all phases)

`raw_v3` is the active dataset (it is the challenge training data: `199,996` simsets, `D1` = SLSim, `D2` = SIMCT); `raw_v2` results are kept as history. No third pipeline or real observations are available, so every transfer conclusion is restricted to D1/D2.

| Phase | Status | Key Findings & Report |
|---|---|---|
| **Phase 1: Dataset Audit** | Complete | 20,000 FITS files = 4,000 complete 5-band objects (`1,000` each in `D1_L`, `D1_N`, `D2_L`, `D2_N`). [`INITIAL_DATASET_AUDIT.md`](reports/dataset_audit/INITIAL_DATASET_AUDIT.md) |
| **Phase 2: Manifest, Splits & EDA** | Complete | Object-level manifest, deterministic `70/15/15` stratified splits (`MIXED`, `D1_TO_D2`, `D2_TO_D1`). [`PHASE_2_EDA_REPORT.md`](reports/eda_v2/PHASE_2_EDA_REPORT.md) |
| **Phase 4: Classical ML & CNN Baselines** | Complete | HistGB (`0.923` MIXED AUC), LogReg (`0.727`/`0.705` cross-pipeline AUC), 5-Band CNN (`0.867` MIXED AUC). [`BASELINE_REPORT.md`](reports/baseline_v2/BASELINE_REPORT.md), [`CNN_BASELINE_REPORT.md`](reports/cnn_v2/CNN_BASELINE_REPORT.md) |
| **Phase 6: Domain-Shift Diagnostics** | Complete | Pipeline classifier (`0.9935` test AUC; `0.9936` lens, `0.9946` non-lens); `background_noise` & `brightness_intensity` dominate. [`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v2/DOMAIN_SHIFT_REPORT.md) |
| **Phase 7: Feature-Group Ablation** | Complete | Asymmetric transfer: `all_features` best for `D1_TO_D2` (`0.702`), `only_background_noise` best for `D2_TO_D1` (`0.711`). [`FEATURE_ABLATION_REPORT.md`](reports/feature_ablation_v2/FEATURE_ABLATION_REPORT.md) |
| **Phase 8: Image Interventions** | Complete | Background/noise normalization reduces pipeline AUC (`0.994->0.975`) with asymmetric transfer (`D2_TO_D1` `+0.057`, `D1_TO_D2` `-0.068`). [`IMAGE_INTERVENTION_REPORT.md`](reports/image_interventions_v2/IMAGE_INTERVENTION_REPORT.md) |
| **Phase 9: Transformation Impact** | Complete | 2,000-resample paired bootstrap confirms significant asymmetric transfer under noise normalization (`D1_TO_D2` `-0.068`, `D2_TO_D1` `+0.057`). [`TRANSFORMATION_IMPACT_REPORT.md`](reports/transformation_impact_v2/TRANSFORMATION_IMPACT_REPORT.md) |
| **Phase 10: CORAL Domain Adaptation** | Complete | CORAL aligns feature covariances but does not improve transfer (`D1_TO_D2` `-0.010`, `D2_TO_D1` `-0.061`). [`CORAL_REPORT.md`](reports/coral_v2/CORAL_REPORT.md) |
| **Phase 11: Improved 5-Band CNN** | Complete | `CNN-4` (Dihedral + Arcsinh) reaches **`0.9601 ± 0.0042`** `MIXED` AUC (`0.6930` `D1_TO_D2`, `0.5003` `D2_TO_D1`); frozen-embedding domain AUC `0.9870`. [`PHASE_11_CNN_REPORT.md`](reports/cnn_v2/PHASE_11_CNN_REPORT.md) |
| **Phase 11D: DANN (5-Band CNN)** | Complete | GRL ($\lambda=0.25$) improves `D2_TO_D1` (`0.5003 -> 0.5849`) while preserving `D1_TO_D2` (`0.6934`). [`DANN_REPORT.md`](reports/dann_v2/DANN_REPORT.md) |
| **`raw_v3`: Audit, Manifest & HDF5** | Complete | `901,298` FITS (`199,996` objects; `119,049` complete 5-band) audited, manifested, and converted to `3.733 GiB` chunked `float32` HDF5 (`PASSED` validation). [`audit_report.md`](reports/dataset_audit_v3/audit_report.md) |
| **`raw_v3`: Splits & Baselines** | Complete | `119,049` complete objects split `70/15/15`; `CNN-4` reaches **`0.9864`** `MIXED` AUC (`0.7103` `D1_TO_D2`, `0.5925` `D2_TO_D1`); ExtraTrees **`0.9567`** `MIXED`. [`baseline_v3_summary.csv`](reports/baseline_v3/baseline_v3_summary.csv), [`cnn_v3_summary.csv`](reports/cnn_v3/cnn_v3_summary.csv) |
| **`raw_v3`: Domain-Shift Diagnostics** | Complete | E1 pipeline AUC **`0.9600`** (`0.9731` lens, `0.9661` non-lens); `CNN-4` embedding domain AUC **`0.9993`**. [`DOMAIN_SHIFT_REPORT.md`](reports/domain_shift_v3/DOMAIN_SHIFT_REPORT.md) |
| **`raw_v3`: Physics-Informed Multi-Band Features** | Complete | `lens_115` HistGB **`0.9807`** `MIXED` AUC (vs `0.9558` E1; paired **`+0.0248`**); cross-pipeline **`0.7446`** `D1_TO_D2` (**`+0.1061`**) and **`0.8946`** `D2_TO_D1` (**`+0.2396`**); masked features raise incomplete-band AUC **`0.9502 -> 0.9696`**; CNN + feature rank fusion reaches **`0.9902`** `MIXED` and **`0.7583`** `D1_TO_D2` but fixed weights hurt `D2_TO_D1`; source-fitted calibration fixes in-distribution ECE (`0.0237 -> 0.0051`) but does not transfer across pipelines. [`LENS_PHYSICS_REPORT.md`](reports/lens_physics_v3/LENS_PHYSICS_REPORT.md) |
| **`raw_v3`: Uncertainty, Feature Evidence & Operations** | Complete | Definitive table with t-intervals and bootstrap CIs (fusion **`0.9902`** `MIXED`; physics full **`0.9807 ± 0.0002`**; `D1_TO_D2` core **`0.7620 ± 0.0021`**; `D2_TO_D1` full **`0.8965 ± 0.0017`**); per-feature transfer evidence shows multi-peak geometry transfers while relative band ratios reverse; at 5% prevalence the source threshold yields 2-12 candidates per lens, while a label-free top-1% mode stays high-purity at ~2% recall; no single-property image intervention closes the gap. [`DEFINITIVE_RESULTS.md`](reports/lens_physics_v3/definitive/DEFINITIVE_RESULTS.md), [`FEATURE_EVIDENCE_REPORT.md`](reports/lens_physics_v3/feature_evidence/FEATURE_EVIDENCE_REPORT.md), [`OPERATIONAL_REPORT.md`](reports/lens_physics_v3/operational/OPERATIONAL_REPORT.md) |

---

## Key Results Summary (`raw_v2`, `seed = 42`)

| Setting | Best Model / Arm | ROC-AUC (95% CI) |
|---|---|---|
| `MIXED` (`n=600`) | HistGradientBoosting (`all_features`) | **0.9226** (`0.9006–0.9408`) |
| `MIXED_D1` (`n=300`) | HistGradientBoosting (`all_features`) | **0.9495** (`0.9256–0.9684`) |
| `MIXED_D2` (`n=300`) | Extra Trees (`all_features`) | **0.8927** (`0.8544–0.9238`) |
| `D1_TO_D2` (`n=300`) | Logistic Regression (`all_features`) | **0.7274** (`0.6687–0.7804`) |
| `D2_TO_D1` (`n=300`) | Extra Trees (`only_background_noise`) | **0.7109** (`0.6520–0.7650`) |

---

## Repository Structure

```text
agn-detection/
├── README.md                  # Project overview, key results, and setup
├── CURRENT_STATUS.md          # Current phase, priorities, and caveats
├── EXPERIMENT_LOG.md          # Chronological experiment and milestone log
├── PROJECT_PLAN.md            # Master 11-phase research checklist
├── AGENT_INSTRUCTIONS.md      # Coding, documentation, and scientific guardrails
├── RESEARCH_QUESTIONS.md      # Primary & supporting research questions (RQ1–RQ10)
├── src/lensed_agn/            # Core reusable Python package (features, FITS I/O, CNN)
├── scripts/                   # Reproducible pipeline scripts (v2 and v3 phases)
├── tests/                     # Automated unit & integration tests (96 passed)
├── notebooks/                 # Exploratory notebooks
├── data/                      # Gitignored raw, interim, and processed data
├── experiments/               # Versioned experiment configs, predictions, metrics, plots
└── reports/                   # Phase-by-phase scientific reports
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

---

## Conclusions & Next-Phase Research Directions (`raw_v3`)

- **Scale vs. Domain Invariance:** Scaling from `4,000` (`raw_v2`) to `119,049` complete 5-band objects (`raw_v3`) improves in-distribution `MIXED` ROC-AUC (`0.9864` `CNN-4`, `0.9567` `ExtraTrees`), but **does not resolve simulation-induced domain shift** (`CNN-4` embeddings remain `0.9993` separable by pipeline; cross-pipeline AUC drops to `0.7103` `D1_TO_D2` and `0.5925` `D2_TO_D1`).
- **Physics-Informed Features:** Calibration-free multi-band features (`lens_115`: normalised shape/morphology, relative band ratios, achromatic multi-peak consistency) beat the historical E1 table on every model and setting: `MIXED` `0.9807` vs `0.9558`, `D1_TO_D2` `0.7446` vs `0.6384`, `D2_TO_D1` `0.8946` vs `0.6550` (HistGB, paired bootstrap CIs exclude zero). Under shift they also beat the five-band CNN (`D2_TO_D1` `+0.302` AUC). Masked features with native `NaN` handling recover most of the loss on the `80,947` incomplete-band objects (`0.9502 -> 0.9696`).
- **Cross-phase synthesis:** [`reports/EVIDENCE_SYNTHESIS.md`](reports/EVIDENCE_SYNTHESIS.md) maps every committed experiment onto RQ1–RQ10 with supported/partial/not-tested status, and lists the open questions for the next phase.
- **Claim boundaries:** all conclusions are restricted to the two simulated pipelines `D1` and `D2`; there is no third simulator and no real observational validation. CNN results are a single seed (`42`), while feature-model results are five-seed means. The official challenge scoring metric and test set are not published yet; the challenge context we do have is summarised in [`reports/CHALLENGE_CONTEXT.md`](reports/CHALLENGE_CONTEXT.md).
- **Next-Phase Mitigation Priorities:**
  1. Per-image outer-annulus MAD background/noise normalization & color-difference channels.
  2. TENT-style entropy minimisation and Fourier Domain Adaptation on `CNN-4` (AdaBN was already tested and rejected: `-0.077` `D1_TO_D2`, `-0.015` `D2_TO_D1` AUC).
  3. Masked self-supervised pretraining across all `199,996` objects (including the `80,947` incomplete-band objects).
  4. Combine the physics-informed feature stack with domain adaptation and calibration work.
