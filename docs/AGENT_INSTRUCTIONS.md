# AGN Lensing Detection — Coding Agent Instructions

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
