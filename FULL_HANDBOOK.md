# AGN Lensing Detection — Research Project Handbook

**Working title:** Understanding and Reducing Simulation Domain Shift in Lensed AGN Detection  
**Repository:** https://github.com/ckhot18/agn-detection  
**Challenge portal:** https://agnchallenge.cbpf.br  
**Status:** Planning / awaiting revised dataset inspection  
**Important:** Results previously obtained on the earlier dataset are preliminary historical results. They must be reproduced on the revised dataset before being treated as current evidence.

---

# 1. Project explanation

The AGN Lensing Static Search Challenge asks participants to identify gravitationally lensed active galactic nuclei (AGNs) from simulated astronomical images. An AGN is the extremely bright central region around a supermassive black hole. When a massive object lies between an AGN and an observer, its gravity can bend the AGN's light. This gravitational lensing can create multiple images, arcs, or distorted light patterns. The machine-learning task is to classify each object as a lensed AGN or a non-lensed AGN.

The challenge data are simulated observations rather than a simple collection of ordinary photographs. Each object is represented using five optical bands, usually called g, r, i, z and y. The challenge includes data produced by two simulation pipelines, SLSim and SIMCT. These pipelines are intended to create useful simulated astronomical observations, but they may produce images with different statistical or observational characteristics. Those differences could include background noise, brightness distributions, image blur, point-spread function (PSF), seeing, pixel scale or other simulation choices. We must inspect the revised data and its documentation before deciding which differences actually exist.

Our first goal is practical: build a reliable detector that can distinguish lensed from non-lensed AGNs and produce predictions in the format required by the challenge. We will begin with transparent classical machine-learning baselines, using image-derived features, and compare them with a small convolutional neural network (CNN) trained directly on the images. Both approaches must use the same carefully defined data splits and evaluation metrics so that the comparison is fair.

Our second goal is scientific: understand whether models trained on these simulations are learning useful lensing evidence or relying on accidental patterns that happen to correlate with the labels in the training data. A model can score highly when training and test data contain examples from both simulation pipelines, yet perform poorly when trained on one pipeline and tested on the other. We will investigate this possible domain shift by comparing the pipelines, measuring how well a separate model can identify the data source, analysing model errors and feature reliance, and running controlled experiments such as feature ablation and physically plausible changes to noise or blur.

Finally, we will test methods that may improve generalisation, such as suitable normalisation, augmentation, reweighting or domain adaptation. We will compare their benefits and costs on held-out data, then select a model and decision threshold suitable for the official challenge evaluation. The final work should include a reproducible prediction pipeline, a fair comparison of classical ML and CNN approaches, a documented analysis of simulation differences, and evidence-backed conclusions about what helps or harms cross-pipeline generalisation. We will not assume in advance that a particular feature causes the domain shift or that one model family must win; those are questions for the experiments to answer.

---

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

# 3. Coding-agent operating rules

## 3.1 The working relationship

The human researcher owns the research direction, scientific questions and decisions. The coding agent is an implementation assistant. It may suggest experiments, identify bugs and challenge assumptions, but it must explain its reasoning and must not silently change the research design.

Use one primary coding agent for a task. A second model can review the change independently. Avoid multiple agents editing the same files at the same time.

## 3.2 Standard workflow for every agent task

1. Give the agent the specific task, not the entire project as one vague instruction.
2. Ask it to read the project plan, agent rules and current status.
3. Ask it to inspect the relevant existing files before proposing changes.
4. Require a short implementation plan: files to change, approach, assumptions, risks and verification.
5. Approve or revise the plan before substantial coding.
6. Ask it to implement only the agreed task.
7. Require tests and a reproducible command to run the new functionality.
8. Review the diff, test output, data impact and scientific interpretation.
9. Merge only after the work is understood and accepted.
10. Update experiment, decision and status logs.

## 3.3 Code readability and comments

The code should be understandable to a beginner who is learning Python. Explain important functions in plain English. Prefer clear names and simple steps over clever compact code.

However, do not write enormous comments that repeat every line of code. Comments become misleading when code changes. Use this standard instead:

- Every important function must have a clear docstring explaining what it does, why it exists, its inputs, its outputs and important side effects.
- Explain difficult scientific or mathematical steps in plain language, with references or equations where useful.
- Add inline comments for non-obvious decisions and reasons, not for obvious statements such as `i += 1`.
- Keep comments next to the code they explain and update them when behaviour changes.
- Use descriptive variable names. Avoid unexplained abbreviations.
- Break long functions into smaller functions with one main responsibility.
- Do not create giant scripts that read data, extract features, train models and generate reports all at once.

### Required function documentation style

Use a format like this for important functions:

```python
def calculate_background_stats(image: np.ndarray) -> dict[str, float]:
    """Measure the typical pixel level and variation in an image.

    In simple terms, this function estimates the background around the
    astronomical object. It returns numerical summaries that can help us
    compare the image backgrounds produced by different simulation pipelines.

    Args:
        image: One 2D image array for a single object and one observing band.

    Returns:
        A dictionary containing documented background statistics.

    Raises:
        ValueError: If the input is not a valid 2D image or has no usable pixels.

    Notes:
        These measurements are image statistics. They must not automatically
        be described as physical sky brightness or calibrated flux.
    """
```

The example is illustrative. The actual method for estimating background must be scientifically justified and documented.

## 3.4 Project structure and software design

- Keep modules focused: data loading, validation, feature extraction, training, evaluation and visualisation should be separate concerns.
- Prefer small reusable functions over copied code.
- Keep notebooks for exploration and visual inspection; move stable, repeated logic into tested Python modules.
- Put changeable settings in configuration files rather than scattering hardcoded values through the code.
- Use `pathlib` for file paths and make paths configurable.
- Use type hints for important function inputs and outputs.
- Add tests for parsing, object grouping, feature calculations, splits and metric calculations.
- Use clear error messages. Never silently skip unreadable data without recording it.
- Use logging for long jobs and save logs to files; do not rely only on terminal output.
- Save model configuration, random seeds, package versions and run identifiers.
- Make outputs reproducible from documented commands.
- Avoid unnecessary frameworks, dependencies and abstractions.

## 3.5 Data safety and performance

- Raw downloaded files are read-only. Never edit or delete them as part of routine processing.
- Write derived data to separate directories with versioned names or manifests.
- Do not load the entire dataset into memory unless its size has been checked and that is practical.
- For large datasets, use batches, memory mapping or chunked processing where appropriate.
- Save progress and checkpoints for expensive runs.
- Do not overwrite experiment outputs. Give each run a unique ID or output directory.
- Check available disk space and RAM before starting large jobs.
- Never upload private data or credentials to external services.
- Do not commit large data files, model weights or secrets to Git unless explicitly approved and permitted by the challenge licence.

## 3.6 Scientific guardrails

- Object IDs, filenames, labels and pipeline identifiers must not be used as lens-classification features.
- Pipeline identity may be used in a separate pipeline-classification experiment or for stratification and analysis.
- All five bands for one object must remain in one split.
- Related or duplicate simulations must be grouped where necessary to avoid leakage.
- Fit learned preprocessing only on training data.
- Keep validation and final test data conceptually separate.
- Do not tune repeatedly against the official test set.
- Never claim that a feature causes a failure based only on correlation or feature importance.
- Distinguish measured facts, model explanations, hypotheses and conclusions.
- Never invent metrics, files, test results or scientific references.
- If an AUC is unexpectedly below 0.5, verify label convention and score orientation before interpreting it.
- Report failed runs and unexpected outcomes rather than hiding them.

## 3.7 Agent task prompt template

```text
We are working on the AGN gravitational-lensing research project.

Read these files first:
- PROJECT_PLAN.md
- AGENT_INSTRUCTIONS.md
- CURRENT_STATUS.md
- Any relevant experiment or decision log entries

TASK:
[Describe one specific task and its expected output.]

Before coding:
1. Explain your understanding of the task in plain English.
2. Inspect the existing code and identify reusable parts.
3. List the files you propose to create or modify.
4. Explain your implementation plan, assumptions and risks.
5. Explain exactly how the result will be tested.

Do not make unrelated changes. Do not modify raw data. Do not start
expensive training unless explicitly requested.

After approval, implement the agreed task. Keep the code modular,
readable and beginner-friendly. Document every important function
with a plain-English docstring, inputs, outputs and relevant caveats.
Add or update tests and run them.

At the end report:
- Files changed
- What was implemented
- Commands actually run
- Tests and their actual results
- Any failures or warnings
- Data and experiment outputs created
- Remaining assumptions or limitations
- Suggested next step

Do not claim that a command, test or experiment ran unless it actually did.
Do not claim a scientific conclusion that the evidence does not support.
```

## 3.8 Independent review prompt

```text
Review this change as an independent software and research reviewer.
Do not assume the implementation is correct because the author says it is.

Check:
1. Does it do only what the task requested?
2. Is the code understandable and modular?
3. Are important functions documented clearly?
4. Are there data leakage risks or incorrect object/band grouping?
5. Are preprocessing and metrics implemented correctly?
6. Are tests adequate and do they cover edge cases?
7. Are results reproducible from the saved configuration?
8. Are scientific interpretations stronger than the evidence permits?
9. Is anything unnecessarily complex or duplicated?

List critical issues first, then smaller improvements. Refer to exact files
and functions. Do not rewrite the code unless asked.
```

---

# 4. Research questions and testable hypotheses

## 4.1 Primary research question

**Which differences between the SLSim and SIMCT simulation domains affect the generalisation of lensed AGN classifiers, and which practical methods improve cross-pipeline performance while preserving useful lensing information?**

This is the central question. It has two connected parts: diagnose the domain shift and test whether it can be reduced.

## 4.2 Supporting research questions

### RQ1 — What are the actual differences between the datasets?

- How do image-value, brightness, background and noise distributions differ between SLSim and SIMCT?
- Are differences consistent across all five bands, or do they vary by band?
- Do available PSF, seeing, pixel-scale, exposure or calibration fields differ?
- Are these differences also present when comparing the same class, or are they partly explained by different lens/non-lens proportions?
- Which differences are directly measured, and which are inferred from documentation?

### RQ2 — How easily can the simulation pipeline be identified?

- Can a classifier distinguish SLSim from SIMCT using image-derived features?
- How well does it perform on held-out objects?
- Which measurements contribute most to pipeline identification?
- Does pipeline identification remain strong when comparing only lensed objects or only non-lensed objects?
- Can pipeline identity be predicted from individual bands, or does it require all five?

### RQ3 — How large is the effect of domain shift on lens detection?

- How does mixed-pipeline performance compare with SLSim-to-SIMCT and SIMCT-to-SLSim performance?
- Is the transfer gap similar in both directions?
- Does the gap vary by class, band, object brightness or lens morphology?
- Are the same examples difficult in both domains?
- Does the gap persist across classical ML and CNN models?

### RQ4 — What information are the models using?

- Which classical features are most predictive on held-out data?
- Do feature importance and permutation importance change between pipelines?
- Are noise, background or brightness features unusually influential?
- Do shape and spatial-structure features transfer more consistently?
- Does a CNN attend to plausible lens structures, or does it appear sensitive to background regions and image edges?
- Are explanations stable across random seeds and model choices?

### RQ5 — Which feature groups are necessary or harmful?

- What happens when brightness, background/noise, shape or spatial features are removed individually?
- Which feature groups improve mixed performance?
- Which feature groups improve or damage cross-pipeline transfer?
- Does removing a feature group reduce performance only slightly on mixed data but substantially improve transfer?
- Which bands or combinations of bands carry the most useful information?

### RQ6 — Which data properties are associated with model failure?

- Are differences in background level or noise associated with errors?
- Are PSF or seeing differences associated with errors on close or faint lenses?
- Are pixel scale or image-size conventions relevant?
- Are calibration or intensity-scaling differences affecting the learned decision boundary?
- Do these relationships remain after controlling for class and other measured differences?

### RQ7 — Can controlled interventions test the suspected mechanisms?

- Does changing background/noise while preserving lens morphology change model predictions?
- Does changing blur or PSF-like effects alter lens detection, and is the effect pipeline-dependent?
- Does controlled brightness scaling change predictions in a way that suggests reliance on brightness shortcuts?
- Are observed effects physically plausible and consistent across classes?
- Do matched samples or carefully controlled interventions support the same interpretation as observational comparisons?

### RQ8 — Which mitigation methods improve generalisation?

- Does normalisation reduce harmful pipeline-specific variation?
- Does physically plausible augmentation improve cross-pipeline performance?
- Does reweighting or resampling improve transfer?
- Does feature selection based on ablation improve robustness?
- Does CORAL or another feature-alignment method help?
- Does domain-adversarial training help the CNN, and does it remove useful lens information?
- What trade-off does each method create between mixed performance and cross-pipeline performance?

### RQ9 — How do classical ML and CNNs compare?

- Which approach performs better on the mixed evaluation?
- Which transfers better across pipelines?
- Which is more data- and compute-efficient?
- Which is easier to diagnose and explain?
- Do they fail on the same examples?
- Can combining their predictions improve performance without hiding weaknesses?

### RQ10 — How far can the findings generalise?

- Do the conclusions hold across random seeds and held-out subsets?
- Would the same conclusions likely hold for a third simulation pipeline?
- Is any real observational validation available?
- Which conclusions are limited to these two simulated domains?

A third pipeline or real telescope data would provide stronger external validation. If neither is available, state that limitation clearly rather than claiming broad real-world generalisation.

## 4.3 Initial hypotheses — possibilities to test, not established facts

| ID | Hypothesis | Evidence that would support it | Evidence that would weaken it |
|---|---|---|---|
| H1 | SLSim and SIMCT have measurable image-distribution differences. | Held-out pipeline classifier performs well and multiple image statistics differ. | Differences are small, unstable or disappear in class-matched comparisons. |
| H2 | Some model performance depends on pipeline-specific background/noise patterns. | Noise/background ablation or controlled changes alter cross-pipeline predictions substantially. | Removing or changing these properties has little consistent effect. |
| H3 | Some morphology-related features are more transferable than nuisance image statistics. | Shape/spatial features retain performance better across pipeline transfer. | Their transfer is no better or worse than other feature groups. |
| H4 | CNNs can learn useful lens morphology but may also learn simulation shortcuts. | CNN diagnostics and controlled tests show sensitivity to both morphology and nuisance properties. | Evidence does not show meaningful sensitivity to the suspected nuisance properties. |
| H5 | Physically plausible augmentation can reduce the transfer gap. | Augmented model improves held-out cross-pipeline results consistently. | Improvement is absent, unstable or only caused by validation leakage. |
| H6 | A simpler classical model may be competitive and easier to diagnose. | Similar or better transfer with lower compute and clearer feature analysis. | CNN has a reproducible, meaningful advantage under the same protocol. |

Do not write any hypothesis as a conclusion until its tests have been completed. A result can be mixed or inconclusive.

---

# 5. Logging and documentation formats

Use a consistent run ID such as `BASELINE-ET-001`, `SHIFT-DOMAIN-001` or `ABL-NOISE-002`. Never overwrite a previous run's results. Store machine-readable configurations and prediction files alongside human-readable summaries.

## 5.1 Experiment log — one entry per experiment

```markdown
# Experiment: [RUN-ID] — [SHORT NAME]

**Date/time:**
**Researcher:**
**Git commit:**
**Dataset version / checksum:**
**Code version:**
**Environment:** Python, key package versions, hardware
**Status:** Planned / Running / Completed / Failed / Inconclusive

## 1. Question
What are we trying to find out?

## 2. Hypothesis
What do we expect, and why? State that this is a hypothesis.

## 3. Experimental design
- Dataset subset:
- Pipeline(s):
- Classes:
- Train/validation/test split:
- Grouping and leakage controls:
- Random seed(s):
- Input features or image bands:
- Preprocessing:
- Model and configuration:
- Baseline/control:
- Metric(s):

## 4. Procedure
Exact command(s) or configuration used:

## 5. Results
| Evaluation setting | Metric | Result | Notes |
|---|---|---:|---|
| Mixed | | | |
| SLSim -> SIMCT | | | |
| SIMCT -> SLSim | | | |

Attach paths to plots, predictions, checkpoints and logs.

## 6. What happened?
Describe the observed result without interpretation first.

## 7. Interpretation
What does the result support? What does it not prove?

## 8. Limitations / possible confounders

## 9. Decision
Keep / reject / repeat / modify / investigate further, with reason.

## 10. Next experiment

## 11. Reproducibility check
Can the run be reproduced from the saved config and command? Yes / No / Not checked.
```

## 5.2 Short sprint report — one per completed sprint

```markdown
# Sprint Report: [SPRINT NUMBER] — [TITLE]

**Dates:**
**Objective:**
**Status:** Completed / Partially completed / Blocked

## What we planned
- 

## What we completed
- 

## Key results
| Experiment ID | Main result | Artifact |
|---|---|---|
| | | |

## What we learned
Explain in plain English. Separate observations from interpretations.

## What failed or changed
Include failed experiments, blockers and deviations from the plan.

## Scientific confidence
What is supported, uncertain or not supported yet?

## Code and data changes
- Files added/changed:
- Tests run and outcomes:
- Dataset/outputs created:
- Git commit:

## Next sprint
**One main objective:**
**Completion criteria:**
**Dependencies or blockers:**
```

## 5.3 Current status — update after every sprint

```markdown
# CURRENT STATUS

**Last updated:**
**Current phase:**
**Latest dataset version:**
**Current Git commit/branch:**

## Overall state
One short paragraph on where the project stands.

## Completed
- 

## Currently working on
- 

## Next three priorities
1.
2.
3.

## Current blockers
- 

## Latest reliable results
| Run ID | Dataset version | Evaluation setting | Metric | Result |
|---|---|---|---|---:|
| | | | | |

## Important caveats
- 

## Relevant files and artifacts
- 
```

## 5.4 Decision log — record important choices

```markdown
# Decision [NUMBER]: [SHORT TITLE]

**Date:**
**Status:** Proposed / Accepted / Rejected / Superseded

## Decision
What did we decide?

## Context
What problem or question required the decision?

## Evidence considered
Which experiment IDs, documentation or constraints informed it?

## Alternatives
What else could we have done?

## Reason
Why is this option preferable?

## Consequences
What does this decision change? What are its risks or limitations?

## Revisit condition
What new evidence would make us reconsider?
```

## 5.5 Hypothesis register — track research questions

```markdown
| Hypothesis ID | Hypothesis | Planned test | Evidence / experiment IDs | Status | Notes |
|---|---|---|---|---|---|
| H1 | | | | Untested | |
```

Allowed status values: `Untested`, `Testing`, `Supported`, `Partially supported`, `Not supported`, `Inconclusive` or `Revised`.

## 5.6 Dataset card / data manifest

```markdown
# Dataset Card

**Dataset name/version:**
**Release date:**
**Source / challenge reference:**
**Download date:**
**Checksum or archive identifier:**
**Licence / usage restrictions:**

## Contents
- Number of objects:
- Number of image files:
- Bands:
- Image dimensions:
- Pipelines:
- Label definitions:
- Class counts by pipeline:

## File and object structure
Explain how file names and paths map to an object and its bands.

## Metadata
| Field | Meaning | Source | Units | Missingness / caveats |
|---|---|---|---|---|
| | | | | |

## Known issues
- Missing or corrupt files:
- Duplicates / related objects:
- Ambiguous metadata:
- Unverified assumptions:

## Processing history
List transformations and output versions. Raw data remains unchanged.
```

## 5.7 Bug / issue report

```markdown
# Issue: [SHORT TITLE]

**Date:**
**Severity:** Blocking / High / Medium / Low
**Affected run or code version:**

## Expected behaviour

## Actual behaviour

## Steps to reproduce

## Error message / evidence

## Suspected cause (if any)

## Fix attempted

## Verification after fix

## Related experiment or decision IDs
```

---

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
