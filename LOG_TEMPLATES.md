# AGN Lensing Detection — Research Logs and Templates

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
