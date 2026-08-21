# Paper Evidence Matrix

> Automatically generated from the project's experimental results and source structure.

This document maps the project's major experimental findings to their source files and identifies what belongs in the short research paper.

## Paper Priority Summary

### CORE CONCLUSION

- **E13** — The strongest contribution is evidence of progressive, reproducible detector degradation under controlled humanization rather than a universal collapse threshold.

### CORE PAPER

- **E03** — Controlled humanization progressively reduces AI detection by TF-IDF detectors.
- **E04** — Under the primary 50% detection criterion, TF-IDF detector performance first falls below 50% at approximately 30% actual editing.
- **E05** — Several linguistic features show reproducible trajectories as humanization increases.
- **E08** — Humanization-related detector degradation is stable across five training random seeds.
- **E11** — Threshold changes alter the precise measured collapse point but preserve the overall degradation pattern.

### SUPPORTING EVIDENCE

- **E01** — Detector disagreement is substantial, particularly across linguistic and TF-IDF detector families.
- **E02** — TF-IDF detector families show greater complementarity with one another than with the linguistic detector.
- **E06** — Stopword ratio is the strongest overall Phase 7 research candidate under the evidence-ranking framework.
- **E09** — SVM collapse location is especially stable across seeds.
- **E10** — Several linguistic feature directions remain stable across all five measured humanization levels.

### GUIDE / PRESENTATION

- **E07** — The Phase 7 multivariate linear model has limited out-of-sample explanatory power.

### APPLICATION / DEMO

- **E12** — A saved multi-detector panel can classify known research samples with high validation performance.

---

## Recommended 2–3 Page Paper Evidence

The following findings should receive the majority of the paper's limited space:

### E03 — Controlled humanization progressively reduces AI detection by TF-IDF detectors.

**Why it belongs:** This is one of the central empirical findings: progressive humanization reduces AI detection.

**Result:** LR detection changed from 94.9% to 13.7%; SVM changed from 98.9% to 9.9%.

**Source:** `results/humanization_detector_results.csv; results/humanization_detector_curves.png`

### E04 — Under the primary 50% detection criterion, TF-IDF detector performance first falls below 50% at approximately 30% actual editing.

**Why it belongs:** Provides the primary measured collapse result and quantifies the main degradation region.

**Result:** LR and SVM first fall below 50% detection at the 0.30 requested level, corresponding to 29.81% actual editing.

**Source:** `results/humanization_detector_results.csv; results/humanization_collapse_summary.csv`

### E05 — Several linguistic features show reproducible trajectories as humanization increases.

**Why it belongs:** Directly connects progressive humanization with measurable linguistic feature trajectories.

**Result:** Strongest associations include stopword ratio (−0.640), noun ratio (+0.541), modifier ratio (+0.445), repetition ratio (−0.404), and type-token ratio (+0.404).

**Source:** `results/phase7_individual_feature_changes.csv; results/phase7_feature_detection_correlations.csv`

### E08 — Humanization-related detector degradation is stable across five training random seeds.

**Why it belongs:** Provides strong robustness evidence that degradation is not explained by a single random training seed.

**Result:** At 29.81% actual editing, LR mean detection = 48.92%; SVM mean detection = 40.00%.

**Source:** `results/phase8_multiseed_summary.csv; results/phase8_multiseed_results.csv`

### E11 — Threshold changes alter the precise measured collapse point but preserve the overall degradation pattern.

**Why it belongs:** Essential sensitivity qualification showing that the exact threshold changes while the overall degradation pattern remains.

**Result:** LR collapse ranged from 29.81% to 39.35%; SVM ranged from 29.81% to 39.35%.

**Source:** `results/phase8_threshold_sensitivity.csv; results/phase8_sensitivity_summary.csv`

### E13 — The strongest contribution is evidence of progressive, reproducible detector degradation under controlled humanization rather than a universal collapse threshold.

**Why it belongs:** This is the integrated contribution of Phases 6–8 and should anchor the paper conclusion.

**Result:** Detection declines strongly with humanization; collapse is stable across seeds; feature trajectories are reproducible; threshold sensitivity does not remove the degradation pattern.

**Source:** `results/phase8_final_validation_summary.csv`

---

## Full Evidence Records

## E01 — Detector disagreement is substantial, particularly across linguistic and TF-IDF detector families.

**Paper priority:** SUPPORTING EVIDENCE

**Priority reason:** Establishes detector-family disagreement and motivates the need for controlled robustness testing.

**Research question:** RQ1

**Phase:** Phase 5

**Experiment:** Detector disagreement analysis

**Dataset/sample:** Research detector evaluation set

**Key metric:** Detector disagreement

**Key result:** Substantial disagreement was observed; TF-IDF detectors disagreed less with each other than with the linguistic detector.

**Statistical evidence:** Phase 5 disagreement and pairwise detector analyses.

**Interpretation:** AI-text detection behavior is detector-family dependent rather than uniform.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Detector disagreement

**Proposed table:** Table 1

**Proposed figure:** Figure 1

**Source result file(s):** `results/detector_disagreement_summary.csv; results/pairwise_disagreement.csv; results/pairwise_disagreement_by_class.csv`

**Source script(s):** `src/analyze_detector_disagreement.py; src/detector_prediction_matrix.py`

**For your guide:** Different detector families do not consistently make the same decisions on the same texts.

**Conference message:** AI detection is not a single uniform measurement.

**Caveat:** Disagreement is specific to the detector families and evaluation data used.

---

## E02 — TF-IDF detector families show greater complementarity with one another than with the linguistic detector.

**Paper priority:** SUPPORTING EVIDENCE

**Priority reason:** Provides additional detail on detector complementarity but can be condensed into the Phase 5 result.

**Research question:** RQ1

**Phase:** Phase 5

**Experiment:** Detector complementarity analysis

**Dataset/sample:** Research detector evaluation set

**Key metric:** Pairwise disagreement

**Key result:** TF-IDF detectors disagree much less with each other than with the linguistic detector.

**Statistical evidence:** Phase 5 pairwise disagreement results.

**Interpretation:** Detector architecture influences classification behavior.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Detector disagreement

**Proposed table:** Table 1

**Proposed figure:** Figure 1

**Source result file(s):** `results/pairwise_disagreement.csv; results/pairwise_disagreement_by_class.csv`

**Source script(s):** `src/detector_prediction_matrix.py`

**For your guide:** The two TF-IDF detectors behave more similarly to each other than either does to the linguistic detector.

**Conference message:** Detector architecture shapes what counts as AI-like.

**Caveat:** This does not establish that one detector family is universally superior.

---

## E03 — Controlled humanization progressively reduces AI detection by TF-IDF detectors.

**Paper priority:** CORE PAPER

**Priority reason:** This is one of the central empirical findings: progressive humanization reduces AI detection.

**Research question:** RQ2

**Phase:** Phase 6

**Experiment:** Progressive humanization detector evaluation

**Dataset/sample:** 6,000 humanized AI samples across six requested levels

**Key metric:** AI detection rate

**Key result:** LR detection changed from 94.9% to 13.7%; SVM changed from 98.9% to 9.9%.

**Statistical evidence:** Phase 6 detector-rate curves and per-level results.

**Interpretation:** Increasing controlled humanization produces a strong decline in detector performance.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Humanization and detection degradation

**Proposed table:** Table 2

**Proposed figure:** Figure 2

**Source result file(s):** `results/humanization_detector_results.csv; results/humanization_detector_curves.png`

**Source script(s):** `src/run_humanization_detectors.py`

**For your guide:** As AI text is progressively edited toward human-like text, both TF-IDF detectors lose the ability to identify it as AI.

**Conference message:** Controlled humanization acts as a systematic stress test for AI detectors.

**Caveat:** Results apply to the experimental humanization procedure and detector models used.

---

## E04 — Under the primary 50% detection criterion, TF-IDF detector performance first falls below 50% at approximately 30% actual editing.

**Paper priority:** CORE PAPER

**Priority reason:** Provides the primary measured collapse result and quantifies the main degradation region.

**Research question:** RQ2

**Phase:** Phase 6

**Experiment:** Detection collapse analysis

**Dataset/sample:** Humanization levels 0.0–0.5

**Key metric:** First measured AI detection rate below 50%

**Key result:** LR and SVM first fall below 50% detection at the 0.30 requested level, corresponding to 29.81% actual editing.

**Statistical evidence:** At 29.81% actual editing: LR detection = 48.2%; SVM detection = 40.2%.

**Interpretation:** A major loss of detection occurs around the 30% measured editing point.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Humanization and detection degradation

**Proposed table:** Table 2

**Proposed figure:** Figure 2

**Source result file(s):** `results/humanization_detector_results.csv; results/humanization_collapse_summary.csv`

**Source script(s):** `src/run_humanization_detectors.py; src/combined_humanization_analysis.py`

**For your guide:** Both TF-IDF detectors cross below 50% AI detection at roughly 30% measured editing.

**Conference message:** Detector collapse appears in a reproducible measured editing region, not at a universal threshold.

**Caveat:** This is not a universal 30% threshold; it is a measured result for this experimental setup.

---

## E05 — Several linguistic features show reproducible trajectories as humanization increases.

**Paper priority:** CORE PAPER

**Priority reason:** Directly connects progressive humanization with measurable linguistic feature trajectories.

**Research question:** RQ3

**Phase:** Phase 7

**Experiment:** Individual feature change and edit-level correlation analysis

**Dataset/sample:** 5,000 Phase 7 feature-change rows

**Key metric:** Spearman correlation with edit level

**Key result:** Strongest associations include stopword ratio (−0.640), noun ratio (+0.541), modifier ratio (+0.445), repetition ratio (−0.404), and type-token ratio (+0.404).

**Statistical evidence:** Phase 7 feature correlations; Phase 8 sensitivity analysis reports n=5000 for the main correlations.

**Interpretation:** Humanization is accompanied by systematic changes in measurable linguistic properties.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Linguistic feature changes

**Proposed table:** Table 3

**Proposed figure:** Figure 3

**Source result file(s):** `results/phase7_individual_feature_changes.csv; results/phase7_feature_detection_correlations.csv`

**Source script(s):** `src/phase7_individual_feature_changes.py; src/phase7_feature_detection_correlation.py`

**For your guide:** Several linguistic properties move consistently with increasing humanization.

**Conference message:** Humanization leaves measurable linguistic trajectories.

**Caveat:** Correlation does not establish causal influence on detector decisions.

---

## E06 — Stopword ratio is the strongest overall Phase 7 research candidate under the evidence-ranking framework.

**Paper priority:** SUPPORTING EVIDENCE

**Priority reason:** Useful for identifying candidate linguistic features, but feature ranking should not dominate the short paper.

**Research question:** RQ3

**Phase:** Phase 7

**Experiment:** Research contribution feature ranking

**Dataset/sample:** 38 integrated research-evidence rows

**Key metric:** Normalized evidence score

**Key result:** Stopword ratio ranked #1 in the Phase 7 evidence-ranking framework.

**Statistical evidence:** Phase 7 research contribution ranking.

**Interpretation:** Stopword ratio combines strong edit-level association with detector-related evidence.

**Evidence strength:** Moderate-Strong

**Claim status:** Supported

**Paper section:** Results — Feature evidence

**Proposed table:** Table 3

**Proposed figure:** Figure 3

**Source result file(s):** `results/phase7_research_contribution_ranking.csv`

**Source script(s):** `src/phase7_research_contribution_ranking.py`

**For your guide:** Stopword ratio was the highest-ranked candidate when multiple evidence dimensions were combined.

**Conference message:** A small set of linguistic features consistently emerges as informative.

**Caveat:** The ranking is an evidence-integration framework, not proof of causal importance.

---

## E07 — The Phase 7 multivariate linear model has limited out-of-sample explanatory power.

**Paper priority:** GUIDE / PRESENTATION

**Priority reason:** Important methodological qualification showing that feature associations do not automatically produce a strong multivariate predictive model.

**Research question:** RQ3

**Phase:** Phase 7

**Experiment:** Multivariate model with grouped cross-validation

**Dataset/sample:** 5,000 usable rows; 30 feature-change variables

**Key metric:** Cross-validated R²

**Key result:** Mean CV R² = 0.0112; training R² = 0.0602.

**Statistical evidence:** Five-fold grouped cross-validation; CV R² SD = 0.0176.

**Interpretation:** Feature associations exist, but this linear model does not strongly explain held-out variation.

**Evidence strength:** Moderate

**Claim status:** Supported

**Paper section:** Results — Multivariate analysis

**Proposed table:** Table 3

**Proposed figure:** —

**Source result file(s):** `results/phase7_multivariate_summary.csv; results/phase7_multivariate_coefficients.csv; results/phase7_multivariate_permutation_importance.csv`

**Source script(s):** `src/phase7_multivariate_model.py`

**For your guide:** The features correlate with detector behavior, but together explain only a small amount of held-out variation with this linear model.

**Conference message:** The study finds associations rather than a complete predictive explanation.

**Caveat:** The result is specific to this model specification and feature representation.

---

## E08 — Humanization-related detector degradation is stable across five training random seeds.

**Paper priority:** CORE PAPER

**Priority reason:** Provides strong robustness evidence that degradation is not explained by a single random training seed.

**Research question:** RQ4

**Phase:** Phase 8

**Experiment:** Multi-seed robustness

**Dataset/sample:** Seeds 13, 21, 42, 77, 123

**Key metric:** AI detection rate across seeds

**Key result:** At 29.81% actual editing, LR mean detection = 48.92%; SVM mean detection = 40.00%.

**Statistical evidence:** At 29.81% actual editing: LR SD = 0.0092; SVM SD = 0.0197.

**Interpretation:** The degradation pattern is not driven by a single train/test split seed.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Robustness

**Proposed table:** Table 4

**Proposed figure:** Figure 4

**Source result file(s):** `results/phase8_multiseed_summary.csv; results/phase8_multiseed_results.csv`

**Source script(s):** `src/phase8_multiseed_robustness.py`

**For your guide:** Changing the training seed produces modest variation while preserving the overall degradation pattern.

**Conference message:** The degradation survives repeated training splits.

**Caveat:** Five seeds provide robustness evidence but do not establish universal generalization.

---

## E09 — SVM collapse location is especially stable across seeds.

**Paper priority:** SUPPORTING EVIDENCE

**Priority reason:** Strong seed-level detail supporting the robustness claim, but too specific to require separate paper space.

**Research question:** RQ4

**Phase:** Phase 8

**Experiment:** Collapse stability

**Dataset/sample:** Five training seeds

**Key metric:** Collapse edit percentage

**Key result:** SVM collapse occurred at 29.81% actual editing for all five seeds; standard deviation = 0.00%.

**Statistical evidence:** 5/5 seeds at requested level 0.30.

**Interpretation:** The measured SVM collapse point is highly stable within this experimental design.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Robustness

**Proposed table:** Table 4

**Proposed figure:** Figure 4

**Source result file(s):** `results/phase8_collapse_stability_summary.csv; results/phase8_collapse_level_frequency.csv`

**Source script(s):** `src/phase8_collapse_stability.py`

**For your guide:** Every one of the five seeds produced the same first-below-50% SVM collapse level.

**Conference message:** The SVM collapse point was identical across five seeds.

**Caveat:** The collapse definition depends on the selected threshold and measured humanization levels.

---

## E10 — Several linguistic feature directions remain stable across all five measured humanization levels.

**Paper priority:** SUPPORTING EVIDENCE

**Priority reason:** Strengthens the reproducibility of linguistic trajectories across humanization levels.

**Research question:** RQ4

**Phase:** Phase 8

**Experiment:** Feature direction stability

**Dataset/sample:** Five non-zero humanization levels

**Key metric:** Direction consistency

**Key result:** Multiple features achieved direction consistency = 1.0, including repetition ratio, type-token ratio, subordinator ratio, auxiliary ratio, proper-noun ratio and noun ratio.

**Statistical evidence:** Phase 8 direction-stability analysis.

**Interpretation:** Several feature trajectories are not isolated level-specific effects.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Results — Robustness

**Proposed table:** Table 4

**Proposed figure:** Figure 4

**Source result file(s):** `results/phase8_direction_stability.csv`

**Source script(s):** `src/phase8_statistical_sensitivity.py`

**For your guide:** Several features move in the same direction at every measured humanization level.

**Conference message:** The linguistic response to humanization is directionally reproducible.

**Caveat:** Direction stability does not imply equal magnitude or causality.

---

## E11 — Threshold changes alter the precise measured collapse point but preserve the overall degradation pattern.

**Paper priority:** CORE PAPER

**Priority reason:** Essential sensitivity qualification showing that the exact threshold changes while the overall degradation pattern remains.

**Research question:** RQ4

**Phase:** Phase 8

**Experiment:** Threshold sensitivity

**Dataset/sample:** Humanization levels and alternative detection thresholds

**Key metric:** Collapse edit range

**Key result:** LR collapse ranged from 29.81% to 39.35%; SVM ranged from 29.81% to 39.35%.

**Statistical evidence:** LR/SVM collapse range = 9.54 percentage points.

**Interpretation:** The exact collapse point is threshold-sensitive, but the qualitative degradation remains.

**Evidence strength:** Moderate

**Claim status:** Supported

**Paper section:** Results — Robustness and sensitivity

**Proposed table:** Table 4

**Proposed figure:** Figure 4

**Source result file(s):** `results/phase8_threshold_sensitivity.csv; results/phase8_sensitivity_summary.csv`

**Source script(s):** `src/phase8_statistical_sensitivity.py`

**For your guide:** Changing the collapse definition shifts the exact point but not the overall conclusion that detection degrades.

**Conference message:** The degradation pattern survives threshold sensitivity.

**Caveat:** The analysis is limited to the tested thresholds and measured humanization levels.

---

## E12 — A saved multi-detector panel can classify known research samples with high validation performance.

**Paper priority:** APPLICATION / DEMO

**Priority reason:** Demonstrates practical implementation and validation, but is not central to the scientific research question.

**Research question:** Application

**Phase:** Phase 9

**Experiment:** Interactive detector application validation

**Dataset/sample:** 200 known research samples

**Key metric:** Accuracy / F1

**Key result:** Panel accuracy = 0.9650; precision = 0.9346; recall = 1.0000; F1 = 0.9662.

**Statistical evidence:** Phase 9 application validation metrics and confusion matrices.

**Interpretation:** The research findings can be packaged into a usable detector application for demonstration.

**Evidence strength:** Strong

**Claim status:** Application result

**Paper section:** Application validation

**Proposed table:** Table 5

**Proposed figure:** Figure 5

**Source result file(s):** `results/phase9_application_validation_metrics.csv; results/phase9_application_validation_confusion_matrices.csv`

**Source script(s):** `src/train_and_save_detector_models.py; src/phase9_application_validation.py`

**For your guide:** The final panel was tested on 200 known research samples and achieved high validation performance.

**Conference message:** The research pipeline produces a working interactive detector prototype.

**Caveat:** This validation uses known research samples and should not be presented as real-world benchmark performance.

---

## E13 — The strongest contribution is evidence of progressive, reproducible detector degradation under controlled humanization rather than a universal collapse threshold.

**Paper priority:** CORE CONCLUSION

**Priority reason:** This is the integrated contribution of Phases 6–8 and should anchor the paper conclusion.

**Research question:** Overall

**Phase:** Phases 6–8

**Experiment:** Integrated final validation

**Dataset/sample:** 6,000 humanization samples; five seeds; Phase 7 feature evidence

**Key metric:** Detection degradation + robustness

**Key result:** Detection declines strongly with humanization; collapse is stable across seeds; feature trajectories are reproducible; threshold sensitivity does not remove the degradation pattern.

**Statistical evidence:** Phase 8 final validation synthesis.

**Interpretation:** The evidence supports a process-level conclusion rather than a universal numerical threshold.

**Evidence strength:** Strong

**Claim status:** Established

**Paper section:** Discussion / Conclusion

**Proposed table:** Table 4

**Proposed figure:** Figure 2 + Figure 4

**Source result file(s):** `results/phase8_final_validation_summary.csv`

**Source script(s):** `src/phase8_final_validation_summary.py`

**For your guide:** The key finding is not that all detectors fail at exactly one percentage, but that controlled humanization causes reproducible degradation associated with linguistic change.

**Conference message:** The contribution is a reproducible stress-testing framework for AI-text detectors.

**Caveat:** Generalization beyond the studied datasets, detectors and humanization procedure requires further validation.

---
