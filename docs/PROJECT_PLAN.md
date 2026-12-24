# AGN Lensing Detection — Chronological Research Plan

# 2. Chronological research workflow

This is the master checklist. It is deliberately broad: not every item will necessarily be needed, and the revised dataset may change the order or scope. Record why an item is skipped or changed.

## Phase 0 — Establish the research protocol

- [ ] Read the latest challenge documentation, data description, rules, official metric and submission format.
- [ ] Save a copy or link to the exact dataset version and its release notes.
- [ ] Write down the primary competition objective separately from the broader research objective.
- [ ] Define the primary research question and the initial hypotheses.
- [ ] Decide the evaluation splits before comparing models.
- [ ] Decide what information is allowed as a lens-classification input and what is only allowed for analysis.
- [ ] Establish a Git workflow, experiment naming convention and immutable raw-data policy.
- [ ] Record software versions, hardware and reproducibility requirements.

**Completion condition:** another researcher can read the plan and understand what will be evaluated, how leakage will be prevented and what evidence will be required for conclusions.

## Phase 1 — Inspect and understand the revised dataset

- [ ] Inventory every file and directory. Count files by pipeline, label and band where possible.
- [ ] Inspect FITS headers and relevant metadata. Record which fields are present, missing or ambiguous.
- [ ] Confirm how filenames map to object IDs, labels, pipelines and bands. Do not assume the old naming scheme is unchanged.
- [ ] Verify that each object has the expected five bands and that all bands belong to the same object.
- [ ] Check image dimensions, data types, units if documented, invalid values, empty images and corrupted files.
- [ ] Check missing bands, duplicate files and duplicate or near-duplicate objects.
- [ ] Verify label definitions, positive-class convention and class balance.
- [ ] Count objects—not just FITS files—per pipeline and class.
- [ ] Identify any shared sources, related simulations, repeated injections or grouping information that should stay together during splitting.
- [ ] Create a data dictionary describing every metadata field and its meaning.
- [ ] Create a manifest with one row per object, including object ID, pipeline, label, paths to all five bands, grouping fields and dataset version.
- [ ] Store the images in a consistent object-level representation, for example an array shaped `(number_of_objects, 5, height, width)`, if practical.
- [ ] Keep original raw data unchanged. Store processed data in a separate location.
- [ ] Save checksums or other identifiers for the downloaded dataset and important processed files.
- [ ] Generate basic image galleries for a sample of positive and negative objects from each pipeline and band.
- [ ] Ask the organisers about unclear metadata or simulation details rather than guessing.

**Completion condition:** we can explain exactly what one training example represents, where its five images are, what its label means and which pipeline produced it.

## Phase 2 — Exploratory data analysis and image diagnostics

Perform these analyses separately by pipeline, label and band wherever possible.

- [ ] Count objects and compare class prevalence across pipelines.
- [ ] Plot pixel-value distributions and robust summaries such as median, standard deviation, percentiles and range.
- [ ] Examine background level and background variation using a documented, consistent method.
- [ ] Inspect brightness and intensity summaries without calling them calibrated fluxes or magnitudes unless calibration is verified.
- [ ] Examine spatial structure: centroids, concentration, moments, ellipticity, shape and other justified image descriptors.
- [ ] Inspect image cutouts visually, including examples that are bright, faint, noisy, unusual or potentially corrupted.
- [ ] Compare the five bands. Check whether a difference is present in all bands or only some.
- [ ] Inspect PSF, seeing, pixel scale, exposure, sky background and calibration metadata if available and meaningful.
- [ ] Determine what is measured directly from pixels and what comes from FITS metadata or documentation.
- [ ] Record any measurement assumptions and limitations.
- [ ] Produce plots with labels, units where known, sample sizes and clear pipeline/class legends.

**Completion condition:** we have a factual description of the dataset and a list of candidate differences to investigate. A visual or statistical difference is not yet proof that it causes model failure.

## Phase 3 — Define leakage-safe evaluation

- [ ] Define one row/group per astronomical object. Keep all five bands for that object together.
- [ ] Investigate whether related simulations or duplicates need to be grouped together as well.
- [ ] Create fixed train, validation and test partitions at object/group level.
- [ ] Use suitable stratification so class composition is understood and, where appropriate, maintained.
- [ ] Keep a mixed-pipeline evaluation where both pipelines are represented in training and held-out data.
- [ ] Create cross-pipeline evaluation in both directions: train on SLSim and test on SIMCT; train on SIMCT and test on SLSim.
- [ ] Where data volume allows, keep validation data separate from the final held-out test data.
- [ ] Fit scalers, imputers, feature selection and other learned preprocessing only on training data.
- [ ] Keep pipeline identity out of the lens-classification feature set. It can be used for separate domain analysis.
- [ ] Keep the official challenge test set untouched until the rules permit its use for final prediction.
- [ ] Document split IDs or grouping rules so every model uses the same evaluation protocol.
- [ ] Check class balance and sample counts in every split.
- [ ] Confirm that there is no overlap of object IDs or known related groups across splits.

**Completion condition:** all models can be compared on identical, documented splits without object-level leakage.

## Phase 4 — Establish simple baselines

Start with simple reference points before complex tuning.

- [ ] Implement a majority-class or simple dummy baseline.
- [ ] Implement Logistic Regression as a simple interpretable reference where appropriate.
- [ ] Implement one or two tree-based models, such as Extra Trees or Random Forest.
- [ ] Implement HistGradientBoosting or another suitable gradient-boosted baseline.
- [ ] Rebuild the planned image-derived feature set from the revised dataset. Version and document every feature.
- [ ] Check for invalid values, extreme scales and redundant features.
- [ ] Fit preprocessing only on the training partition.
- [ ] Train a small CNN directly on the five-band images.
- [ ] Keep the CNN architecture and training procedure modest at first; record compute constraints.
- [ ] Use the same object splits for classical ML and CNN comparisons.
- [ ] Record training time, inference time, memory use and model size as well as predictive metrics.
- [ ] Save model configurations, seeds, logs, predictions and checkpoints.
- [ ] Run mixed-pipeline and both cross-pipeline evaluations for each baseline where the protocol permits.

**Completion condition:** we have trustworthy baseline performance and know whether the earlier results reproduce on the revised dataset.

## Phase 5 — Evaluate models properly

Do not use accuracy alone, especially if lensed objects are rare.

- [ ] Calculate ROC-AUC.
- [ ] Calculate PR-AUC / average precision and report the positive-class prevalence for context.
- [ ] Calculate precision, recall, F1 and a confusion matrix at a clearly stated threshold.
- [ ] Report balanced accuracy where useful.
- [ ] Examine recall at a fixed false-positive rate, or precision at a required recall, if relevant to the challenge.
- [ ] Examine threshold sensitivity rather than treating 0.5 as automatically correct.
- [ ] Check probability calibration using appropriate tools such as reliability plots and Brier score when probabilities matter.
- [ ] Report performance separately for mixed, SLSim-to-SIMCT and SIMCT-to-SLSim settings.
- [ ] Report per-band or relevant subgroup performance where sample size supports it.
- [ ] Use confidence intervals or bootstrap estimates where practical, resampling at object/group level.
- [ ] Verify positive-class labels and score orientation. An AUC below 0.5 can sometimes indicate reversed labels or score direction; investigate before interpreting it as a model failure.
- [ ] Record the exact threshold, split, seed and prediction file used for each metric.

**Completion condition:** every reported score can be traced to a saved prediction file, a known split and a reproducible evaluation command.

## Phase 6 — Measure and characterise domain shift

- [ ] Train a separate pipeline classifier to distinguish SLSim from SIMCT using permitted image-derived information.
- [ ] Evaluate its performance on held-out objects and report ROC-AUC, PR-AUC where useful, and a confusion matrix.
- [ ] Compare feature distributions between pipelines, by band and class.
- [ ] Use suitable statistical summaries or distances, such as effect sizes, Kolmogorov–Smirnov statistics or Wasserstein distance, with care about sample size and multiple comparisons.
- [ ] Compare distributions of image-level measurements and available physical/simulation metadata.
- [ ] Use PCA or UMAP only as exploratory visualisation, not as proof of a causal mechanism.
- [ ] Examine classical model feature importance and permutation importance on held-out data.
- [ ] Use SHAP or other explanations only where their assumptions, cost and interpretation are understood.
- [ ] For the CNN, use suitable diagnostics such as occlusion or saliency maps cautiously; visual explanations are not proof of what the model causally uses.
- [ ] Inspect false positives and false negatives from each pipeline.
- [ ] Determine whether the same kinds of lens examples fail in both pipelines or whether errors are pipeline-specific.
- [ ] Compare easy and difficult examples, such as faint systems, close image pairs, complex arcs or unusual morphologies, if labels and sample sizes allow.

**Completion condition:** a ranked list of plausible domain differences and model behaviours, each labelled as observed, suspected or not supported.

## Phase 7 — Run ablation studies

Ablation asks: what changes when we remove one input group or part of the data?

- [ ] Define feature groups before running ablations: for example brightness/intensity, background/noise, shape/morphology and spatial-structure features.
- [ ] Train the full-feature baseline.
- [ ] Remove one feature group at a time and retrain using the same splits and comparable tuning.
- [ ] Compare mixed and cross-pipeline metrics, not just one overall score.
- [ ] Test individual bands and selected band combinations where scientifically justified.
- [ ] Compare a simple feature-only model with a model using the full five-band images.
- [ ] Consider metadata-only diagnostic models separately; do not silently include pipeline identity in the lens detector.
- [ ] Check whether performance changes are stable across seeds or resamples.
- [ ] Record the effect on both predictive performance and the ability to transfer across pipelines.

**Interpretation caution:** if removing noise-related features improves transfer, that is evidence that those features may be harmful in this evaluation. It does not, by itself, prove that noise is the sole cause of domain shift.

## Phase 8 — Test specific hypotheses with controlled experiments

Use evidence from Phases 2, 6 and 7 to choose interventions. Avoid changing many things at once.

- [ ] Select one specific hypothesis and write down what result would support or weaken it.
- [ ] Create controlled image transformations that change one property at a time where physically plausible: noise level, background level, blur/PSF, brightness or related properties.
- [ ] Preserve the lens morphology when testing changes intended to affect only the observing conditions.
- [ ] Use suitable controls and compare transformed and untransformed examples.
- [ ] Check that transformations do not create unrealistic images or alter labels.
- [ ] Where possible, match or reweight samples so a candidate variable is less confounded with other differences.
- [ ] Test whether the model prediction changes under the intervention, and whether that change is consistent across classes and pipelines.
- [ ] Record all assumptions, transformation parameters and limitations.
- [ ] Ask simulation experts or organisers for guidance where the physical realism of an intervention is uncertain.

**Completion condition:** each tested hypothesis has a clear outcome: supported, weakened, rejected or inconclusive. Do not claim causation beyond what the intervention actually establishes.

## Phase 9 — Test mitigation methods

Only test methods connected to observed problems or explicit hypotheses.

- [ ] Try appropriate per-image or dataset-level normalisation, ensuring statistics are fitted without test leakage.
- [ ] Try physically plausible augmentation, such as rotations or controlled variations in noise/blur, if valid for the data.
- [ ] Try class weighting or sampling changes if class imbalance is affecting training.
- [ ] Try feature selection or robust feature transformations if ablation suggests unstable feature groups.
- [ ] Consider domain reweighting if the training and target distributions can be estimated reliably.
- [ ] Consider feature-statistic alignment methods such as CORAL, with clear source/target protocol.
- [ ] Consider domain-adversarial learning only if implementation complexity and data volume justify it.
- [ ] Compare each mitigation with the corresponding baseline on the same splits.
- [ ] Record whether mixed-pipeline performance, cross-pipeline transfer or both improve.
- [ ] Record trade-offs: a method may improve transfer while reducing performance on the official mixed distribution.
- [ ] Avoid selecting a method based on repeated peeking at the held-out test set.

**Completion condition:** we know which tested methods help, harm or make no reliable difference under our evaluation protocol.

## Phase 10 — Final model selection and challenge submission

- [ ] Confirm the official challenge evaluation metric, submission schema and test-set rules.
- [ ] Choose the model based on the actual challenge objective, using validation data to estimate official-test performance.
- [ ] Keep the scientifically robust model comparison separate from the competition submission decision if their objectives differ.
- [ ] Select the decision threshold using validation data if binary labels are required.
- [ ] Check probability calibration if the submission requires probabilities or ranks.
- [ ] Retrain using the permitted training data and documented configuration.
- [ ] Run the final prediction pipeline from a clean environment or documented setup.
- [ ] Validate row count, object order/IDs, missing predictions, value ranges and submission format.
- [ ] Save the exact model, code version, configuration and prediction file submitted.
- [ ] Record submission date, identifier and any feedback received.

**Completion condition:** the submission can be reproduced and every prediction maps to the correct challenge object.

## Phase 11 — Write up and archive the research

- [ ] Describe the challenge, data and simulation pipelines accurately.
- [ ] Describe preprocessing, splits, leakage controls and metrics.
- [ ] Report classical ML and CNN baselines under the same protocol.
- [ ] Present domain-shift measurements and error analysis.
- [ ] Present ablation and controlled-experiment results.
- [ ] Present mitigation experiments, including failures and trade-offs.
- [ ] Separate observations, interpretations and speculation.
- [ ] State limitations, especially lack of a third pipeline or real observational validation if that remains the case.
- [ ] Include reproducibility instructions and software/data version information.
- [ ] Prepare a concise challenge summary and, if evidence warrants, a research-paper draft.

**Completion condition:** another technically capable person can reproduce the main results and understand which conclusions are supported by the evidence.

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

---

# 9. Post-plan addendum - `raw_v3` execution record (2026-12)

The phases above were written before the `raw_v3` data arrived. This addendum
records the work actually completed and supersedes the open checklist items
where evidence exists.

- [x] Audit, manifest, HDF5 conversion, and frozen object-level splits for `raw_v3`.
- [x] E1/CNN baselines and pipeline-separability diagnostics.
- [x] Physics-informed multi-band features (115), masked extraction for incomplete objects, all-object splits.
- [x] Feature-group and band ablations, five-seed robustness, paired bootstrap, definitive uncertainty table, protocol audit.
- [x] Incomplete-band masked training (incomplete-object AUC 0.9502 -> 0.9696).
- [x] CNN/feature rank fusion, calibration transfer, stability-based selection, AdaBN, single-property image interventions.
- [x] Per-feature transfer evidence and prevalence-aware operational evaluation.
- [x] Cutout-pairing/leakage audit: numeric IDs do not pair related cutouts; pervasive near-duplicate similarity has no usable grouping threshold, so object-level splits are retained and the limitation documented.
- [x] Physics-vs-fingerprint decomposition: the global style axis does not explain lens detection; pipeline-dependent information is local.
- [x] Matched-PSF and morphology interventions (rotation controls, second-image flux, peak-separation warp).
- [x] Label-free adaptation: target moment matching (positive for LogReg only;
  hurts HistGB `-0.116`/`-0.140`), agreement-weighted fusion (seed 42; does
  not beat feature-only under shift), five extended invariant features (neutral),
  CNN dihedral TTA (three seeds), shift-aware fusion, and combined pipeline
  (best `MIXED` `0.9918`; no transfer gain).
- [x] Matched-PSF and morphology interventions (rotation controls, second-image
  flux, peak-separation warp), SVM baselines, leakage sensitivity, and
  domain-randomised training (helps randomised renderings, hurts clean
  transfer).
- [x] Submission writer CLI with tests (schema-agnostic; official schema
  integration still blocked).
- [x] Multi-seed CNN (three seeds) and provisional paired recomputations from
  saved predictions; post-hoc disclosure and source-only January selection rule
  (`reports/MODEL_SELECTION_2026-12-24.md`) plus consistency audit
  (`reports/AUDIT_INCONSISTENCIES_2026-12-24.md`).

Remaining, blocked, or explicitly out of scope for now:

- [ ] Official challenge test-set integration and final submission (test set not released; metric unpublished).
- [ ] Multi-seed re-runs of seed-42-only analyses (fixed/shift-aware fusion,
  operational evaluation, style decomposition, combined feature member).
- [ ] Doubles/quads sub-classification (subtype labels not available).
- [ ] External validation with a third simulator or real observations.
- [ ] Masked self-supervised pretraining (still open; domain-randomised
  training has been tested and is negative on clean transfer).

The current research plan is maintained in `reports/RESEARCH_PLAN_JAN.md`.
