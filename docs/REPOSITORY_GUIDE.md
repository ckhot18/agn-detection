# AGN Lensing Detection — Repository and Workflow Guide

> **Note.** This document is the original handbook guidance. The current
> repository layout is documented in [`../README.md`](../README.md). Long-form
> project documents now live in `docs/`.

# 6. Recommended repository conventions

A practical starting structure is:

```text
agn-detection/
├── README.md
├── PROJECT_PLAN.md
├── RESEARCH_QUESTIONS.md
├── AGENT_INSTRUCTIONS.md
├── CURRENT_STATUS.md
├── EXPERIMENT_LOG.md
├── DECISION_LOG.md
├── HYPOTHESIS_REGISTER.md
├── DATASET_CARD.md
├── configs/
├── data/
│   ├── raw/                 # Never edit original files
│   ├── processed/
│   └── metadata/
├── notebooks/               # Exploration, not production pipelines
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── analysis/
├── tests/
├── experiments/
│   ├── baseline/
│   ├── domain_shift/
│   ├── ablation/
│   └── mitigation/
├── reports/
│   ├── sprint_reports/
│   └── figures/
└── submissions/
```

Do not create all modules before understanding the revised data. Establish the documentation first, then let implementation follow the actual data structure.

## Naming conventions

- Experiment IDs: `BASELINE-ET-001`, `CNN-BASE-001`, `SHIFT-DOMAIN-001`, `ABL-NOISE-001`, `MIT-AUG-001`.
- Configurations: save one configuration file per meaningful run.
- Outputs: use unique run folders; never overwrite previous results.
- Figures: include run ID and what is plotted in the filename.
- Features: maintain a feature dictionary with definition, units if known, calculation and caveats.

## Git habits

- Keep `main` stable.
- Use a short-lived branch for each substantial task or experiment.
- Review `git diff` before accepting agent changes.
- Commit after verified milestones.
- Do not commit raw datasets, large generated files or secrets without checking repository policy, data licence and `.gitignore`.
- Never allow an agent to force-push, delete important files, change repository visibility or publish a submission without explicit approval.

---

# 7. Important scientific cautions

1. **Mixed performance and generalisation are different questions.** A high score on a mixed SLSim/SIMCT test set may be enough for a challenge whose official test distribution is similar. It does not prove transfer to a new simulation pipeline or real observations.
2. **Cross-pipeline testing is not proof of learning physics.** It is a stronger robustness test than a random mixed split, but a third pipeline or real data is a stronger external test.
3. **A pipeline classifier identifies differences, not their causes.** High pipeline-classification performance shows that the domains are distinguishable from the chosen inputs. It does not identify which physical or simulation mechanism is responsible.
4. **Feature importance is not causation.** Ablation, matching and controlled interventions provide stronger evidence, but their assumptions must still be checked.
5. **A CNN is not automatically superior or more scientific.** It can learn useful morphology and can also learn shortcuts. Compare it fairly against classical ML.
6. **Do not assume pixel values are calibrated fluxes.** Verify the image units, calibration and zero point before describing them as physical flux, magnitudes or colours.
7. **Prevent object-level leakage.** All bands and related samples must be grouped correctly before splitting.
8. **Check AUC orientation and labels.** Unexpected AUC below 0.5 requires checking the positive class and score direction.
9. **Report failed and negative results.** A rejected hypothesis is a legitimate research outcome.
10. **Keep challenge success and scientific contribution distinct.** The best competition submission and the most robust research model may not be the same model.

---

# 8. Immediate preparation before the revised dataset is analysed

- [ ] Create the documentation files from this handbook, separating them into repository files if useful.
- [ ] Review the existing repository and preserve working code and tests.
- [ ] Check the latest challenge instructions and revised-data documentation.
- [ ] Set up Git branches and a `.gitignore` for raw data, environments, checkpoints and temporary outputs.
- [ ] Prepare the first agent task: inspect the revised FITS data and produce a report only. Do not train models yet.
- [ ] Decide where raw, processed and derived data will live, and check available storage.
- [ ] Prepare a small sample-based inspection so we can validate assumptions before processing the full dataset.
- [ ] Update this plan only when new evidence or challenge requirements justify a change.

**First action when the data arrives:** inspect and validate it. Do not assume the old file structure, old sample counts or old performance results still apply.
