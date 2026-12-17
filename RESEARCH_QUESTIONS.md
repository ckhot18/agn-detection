# AGN Lensing Detection — Research Questions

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
