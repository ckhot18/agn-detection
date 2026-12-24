# E1 and E2 decisions, in simple language

> **Historical note:** this explainer describes the early 4,000-object `raw_v1`
> E1/E2/E3 development runs (see `PROJECT_HANDOFF.md`).  Current `raw_v3`
> results and limitations are in [`../README.md`](../README.md),
> [`EVIDENCE_SYNTHESIS.md`](EVIDENCE_SYNTHESIS.md), and
> [`lens_physics_v3/LENS_PHYSICS_REPORT.md`](lens_physics_v3/LENS_PHYSICS_REPORT.md).

## What we are building

Each space object has five tiny pictures: one per colour band. E1 turns those five pictures into a small table of careful measurements. E2 teaches a tree-based model from that table to distinguish likely lenses from non-lenses.

## E1: the measuring stage

Think of the background as the dark tabletop behind a toy. We estimate its middle brightness and its normal wiggle size separately in every picture. A bright dot is then described by how many normal wiggles it is above that tabletop. This is useful because the FITS files do not say what physical unit their pixels use.

The saved measurements include brightness above background, centre brightness in small and larger circles, peak strength, centre offset, shape stretch, and how many bright local peaks the five-colour stack contains. Multiple compact peaks and their spacing can be clues for a lensed AGN. They are clues, not a claim that every peak is a real astronomical source.

We do **not** make magnitudes or colours: the header has no verified calibration/zero point. We also do not put filenames, object IDs, labels, or pipeline names into the measurement columns.

## E2: the first classifier

Extra Trees is a forest of many simple question trees. It is chosen because it is fast on 4,000 rows, works well with varied measurements, needs no GPU, and can reveal which measurements it used. The 400 trees use CPU RAM comfortably on this device.

The validation split happens by whole object. That means all five pictures of a single object are always together; no colour picture can leak into the answer sheet. The split is balanced by target class and fixed with seed 42 so it can be repeated.

The report records precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and recall at 90% precision. Accuracy alone can hide a model that creates too many false lens alerts.

## First completed run

E1 processed all 4,000 objects into 56 measurements in about 37 seconds. E2 used 3,200 objects for learning and held out 800 whole objects. Its first random-split check gave ROC-AUC 0.940, PR-AUC 0.921, precision 0.863, recall 0.930, and F1 0.895. In plain language: on this particular held-out mix, it found 372 of 400 lenses and incorrectly flagged 59 of 400 non-lenses. These numbers are a starting ruler, not a competition score.

## Important limitation

E2's first score is a random internal check, not the final science result. The dataset has two simulation pipelines. A later experiment must train on one and test on the other to see whether the model learned physics rather than one simulator's visual style.

## E3: the boosting experiment

E3 uses a different kind of tree model called histogram gradient boosting. Instead of building many unrelated trees and taking a vote, it builds small trees in sequence. Each new tree tries to fix some mistakes made by the earlier ones. It is built into scikit-learn, runs on the CPU, and fits safely within this computer's memory; no new large package or GPU is needed.

The final 20% of whole objects stays sealed until scoring. From the other 80%, E3 quietly holds back another small piece to decide when to stop adding trees. This is like practising with a quiz before taking the exam. It guards against adding trees until the model memorises noise. Both classes get equal total training weight, so neither type gets ignored because of its count.

E3 remains an internal random-split baseline. It is useful only as a fair comparison to E2 on the same measurements; it cannot prove that the method transfers between SLSim and SIMCT.

## First E3 result

E3 stopped after 285 of its allowed 300 rounds. On the sealed 800-object test split it produced ROC-AUC 0.951, PR-AUC 0.937, precision 0.894, recall 0.905, and F1 0.899. It found 362 of 400 lenses and incorrectly flagged 43 of 400 non-lenses. Compared with E2, it produced fewer false alerts (43 instead of 59) but also found slightly fewer lenses (362 instead of 372) at the default 0.5 decision threshold. The probability threshold can be chosen later based on the desired astronomer workload; it was not tuned here.

## How to run

From the repository root, use the project virtual environment:

```powershell
.venv\Scripts\python scripts\extract_e1_features.py
.venv\Scripts\python scripts\train_e2_baseline.py
.venv\Scripts\python scripts\train_e3_gradient_boosting.py
```

Outputs ignored by Git go under `data/processed/`, `models/`, and `reports/`.
