# AI Text Detector Research Experiment Log

> **Purpose:** Full implementation, execution, reproducibility, troubleshooting, validation, and final project record.
>
> This document records the experimental progression, scripts, commands, datasets, important outputs, implementation issues, fixes, research decisions, and conclusions for the complete AI Text Detector Research project.
>
> Unlike the main research report, this document intentionally preserves implementation-level details and execution history.

---

# 0. Project Status

## Current Status

**PROJECT COMPLETE — PHASES 1–10 COMPLETE**

The project progressed through:

```text
Phase 1  — Dataset / experimental preparation
Phase 2  — Feature extraction / baseline preparation
Phase 3  — Detector baseline experiments
Phase 4  — Baseline evaluation / preparation
Phase 5  — Detector disagreement analysis
Phase 6  — Controlled humanization
Phase 7  — Feature / detector mechanism analysis
Phase 8  — Robustness and statistical validation
Phase 9  — Reusable detector models + interactive application
Phase 10 — Final project audit
````

The experimental research pipeline is complete.

The application layer is also complete.

The final project audit confirms that the expected implementation, research outputs, models, and documentation are present.

---

# 1. Experimental Architecture

The project follows this progression:

```text
DATASET
   │
   ▼
FEATURE EXTRACTION
   │
   ▼
BASELINE DETECTORS
   │
   ▼
DETECTOR DISAGREEMENT
   │
   ▼
DISAGREEMENT FEATURE ANALYSIS
   │
   ▼
CONTROLLED HUMANIZATION
   │
   ▼
DETECTOR DEGRADATION
   │
   ▼
INDIVIDUAL FEATURE TRAJECTORIES
   │
   ▼
FEATURE ↔ DETECTOR RELATIONSHIPS
   │
   ▼
MULTIVARIATE ANALYSIS
   │
   ▼
CROSS-DETECTOR ANALYSIS
   │
   ▼
RESEARCH FEATURE RANKING
   │
   ▼
MULTI-SEED ROBUSTNESS
   │
   ▼
COLLAPSE STABILITY
   │
   ▼
SENSITIVITY ANALYSIS
   │
   ▼
FINAL VALIDATION
   │
   ▼
REUSABLE DETECTOR MODELS
   │
   ▼
INTERACTIVE APPLICATION
   │
   ▼
APPLICATION VALIDATION
   │
   ▼
FINAL PROJECT AUDIT
```

---

# 2. Core Dataset

The main dataset contains:

```text
Total rows: 40,000

AI rows:     20,000
Human rows:  20,000
```

The main detector split uses:

```text
Training: 32,000
Testing:   8,000
```

Primary train/test configuration:

```text
test_size = 0.20
random_state = 42
stratify = source
```

---

# 3. Phase 1 — Dataset Preparation

## Objective

Prepare a controlled dataset suitable for AI-vs-human detector experiments.

## Main Output

```text
data/length_controlled_sample.csv
```

## Dataset Size

```text
40,000 rows

20,000 AI
20,000 human
```

## Status

**COMPLETE**

---

# 4. Phase 2 — Linguistic Feature Extraction

## Objective

Extract lexical, part-of-speech, and syntactic properties from the dataset.

The project uses 30 primary linguistic features.

## Feature Groups

### Lexical

```text
type_token_ratio
avg_word_length
word_length_std
repetition_ratio
stopword_ratio
punctuation_density
comma_density
question_density
exclamation_density
digit_density
uppercase_density
```

### POS Features

```text
noun_ratio
verb_ratio
adjective_ratio
adverb_ratio
pronoun_ratio
determiner_ratio
preposition_ratio
conjunction_ratio
subordinator_ratio
auxiliary_ratio
proper_noun_ratio
number_ratio
```

### Dependency Features

```text
root_ratio
subject_ratio
object_ratio
modifier_ratio
prepositional_modifier_ratio
avg_dependency_depth
max_dependency_depth
```

## Outputs

```text
results/lexical_features.csv
results/syntactic_features.csv
```

## Status

**COMPLETE**

---

# 5. Phase 3 — Baseline Detector Construction

Three detector families are used.

---

## Detector A — TF-IDF Logistic Regression

Configuration:

```text
max_features = 100000
ngram_range = (1, 2)
sublinear_tf = True
max_iter = 1000
```

---

## Detector B — TF-IDF Linear SVM

Configuration:

```text
LinearSVC
random_state = 42
```

---

## Detector C — Linguistic Logistic Regression

The 30 linguistic variables are standardized using:

```text
StandardScaler
```

and classified using Logistic Regression.

---

# 6. Phase 4 — Baseline Evaluation / Preparation

Phase 4 establishes the baseline detector evaluation and prepares the detector outputs required by the disagreement and humanization experiments.

The baseline pipeline establishes:

```text
AI-vs-human classification
TF-IDF representations
linguistic representations
detector predictions
detector probabilities/scores
```

The resulting detector outputs are reused by later phases.

## Status

**COMPLETE**

---

# 7. Phase 5 — Detector Disagreement

## Objective

Determine whether different detector families disagree systematically on the same texts and whether disagreement is associated with linguistic properties.

## Research Groups

```text
AI_all_correct
AI_disagreement_correct
AI_detection_failure
Human_all_correct
Human_disagreement_correct
Human_detection_failure
```

## Group Sizes

```text
AI_all_correct                 2824
Human_all_correct              2642
Human_disagreement_correct      905
AI_disagreement_correct         853
Human_detection_failure         463
AI_detection_failure            331
```

## Matched Rows

```text
8018 / 8018
```

---

# 8. Phase 5 — Feature Comparison

## AI Easy vs Disagreement

Strong differences included:

```text
stopword_ratio
type_token_ratio
repetition_ratio
avg_word_length
auxiliary_ratio
root_ratio
avg_dependency_depth
determiner_ratio
word_length_std
subordinator_ratio
```

Strong approximate effect sizes:

```text
stopword_ratio       -0.399
type_token_ratio      0.394
repetition_ratio     -0.394
avg_word_length       0.340
auxiliary_ratio      -0.319
```

---

# 9. Phase 5 — Human Easy vs Disagreement

Strong differences included:

```text
root_ratio
avg_dependency_depth
type_token_ratio
repetition_ratio
punctuation_density
determiner_ratio
adverb_ratio
max_dependency_depth
auxiliary_ratio
pronoun_ratio
```

Strong approximate effects:

```text
root_ratio             -0.488
avg_dependency_depth    0.447
type_token_ratio       -0.318
repetition_ratio        0.318
punctuation_density    -0.307
```

---

# 10. Phase 5 Outputs

```text
results/disagreement_group_feature_summary.csv
results/disagreement_feature_tests.csv
results/disagreement_groups_with_features.csv
```

Figures:

```text
results/ai_all_correct_vs_ai_disagreement_correct_effect_sizes.png
results/ai_disagreement_correct_vs_ai_detection_failure_effect_sizes.png
results/human_all_correct_vs_human_disagreement_correct_effect_sizes.png
results/human_disagreement_correct_vs_human_detection_failure_effect_sizes.png
results/feature_type_token_ratio_groups.png
results/feature_repetition_ratio_groups.png
results/feature_stopword_ratio_groups.png
results/feature_avg_word_length_groups.png
results/feature_avg_dependency_depth_groups.png
results/feature_root_ratio_groups.png
results/feature_word_length_std_groups.png
results/feature_auxiliary_ratio_groups.png
```

## Status

**COMPLETE**

---

# 11. Phase 6 — Humanization Dataset Creation

## Script

```text
src/create_humanization_dataset.py
```

## Command

```powershell
python src/create_humanization_dataset.py
```

## WordNet

The script checked/downloaded the required WordNet resources.

## Input

```text
40,000 rows
20,000 AI rows
```

## Sampling

```text
1,000 AI texts selected
```

## Humanization Levels

```text
0.0
0.1
0.2
0.3
0.4
0.5
```

## Output

```text
6,000 rows
1,000 original texts
```

---

# 12. Phase 6 — Actual Humanization Levels

Observed mean actual modification:

| Requested | Actual |
| --------: | -----: |
|       0.0 |  0.00% |
|       0.1 |  9.85% |
|       0.2 | 19.85% |
|       0.3 | 29.81% |
|       0.4 | 39.35% |
|       0.5 | 43.70% |

Output:

```text
data/humanization_dataset.csv
```

## Status

**COMPLETE**

---

# 13. Phase 6 — TF-IDF Humanization Experiment

## Script

```text
src/run_humanization_detectors.py
```

## Command

```powershell
python src/run_humanization_detectors.py
```

## Training

```text
Dataset: 40,000
Training: 32,000
Testing: 8,000
```

## Detector Results

| Actual edit |    LR |   SVM |
| ----------: | ----: | ----: |
|       0.00% | 94.9% | 98.9% |
|       9.85% | 89.2% | 95.3% |
|      19.85% | 74.5% | 74.3% |
|      29.81% | 48.2% | 40.2% |
|      39.35% | 22.1% | 18.3% |
|      43.70% | 13.7% |  9.9% |

## Outputs

```text
results/humanization_detector_results.csv
results/humanization_detector_individual_predictions.csv
```

Individual prediction columns:

```text
original_id
humanization_level
actual_edit_percentage
lr_prediction
lr_ai_probability
svm_prediction
svm_ai_probability
```

## Status

**COMPLETE**

---

# 14. Phase 6 — Linguistic Humanization Features

## Script

```text
src/humanization_linguistic_features.py
```

## Command

```powershell
python src/humanization_linguistic_features.py
```

## Runtime

Approximately:

```text
06:34
```

## Output

```text
results/humanization_linguistic_results.csv
```

---

# 15. Phase 6 — Linguistic Feature Trends

Observed:

```text
humanization_level   TTR       repetition   avg_word_length   avg_dep_depth

0.0                  .4665     .5335        4.5482            3.3736
0.1                  .5026     .4974        4.5603            3.3350
0.2                  .5262     .4738        4.5763            3.2899
0.3                  .5363     .4637        4.5896            3.2572
0.4                  .5337     .4663        4.6007            3.2144
0.5                  .5265     .4735        4.6024            3.1941
```

---

# 16. Phase 6 — Linguistic Detector

## Script

```text
src/run_linguistic_humanization_detector.py
```

## Command

```powershell
python src/run_linguistic_humanization_detector.py
```

## Results

| Level | Detection |
| ----: | --------: |
|   0.0 |     64.0% |
|   0.1 |     58.8% |
|   0.2 |     52.8% |
|   0.3 |     50.1% |
|   0.4 |     46.5% |
|   0.5 |     46.1% |

Outputs:

```text
results/humanization_linguistic_detector_results.csv
results/humanization_linguistic_predictions.csv
```

---

# 17. Phase 6 — Combined Humanization Analysis

## Script

```text
src/combined_humanization_analysis.py
```

## Command

```powershell
python src/combined_humanization_analysis.py
```

## Main Collapse Findings

```text
Linguistic:
first below 50% = 39.35%

Logistic Regression:
first below 50% = 29.81%

SVM:
first below 50% = 29.81%
```

## Outputs

```text
results/combined_humanization_results.csv
results/humanization_collapse_summary.csv
```

---

# 18. Phase 6 — Humanization Figures

## Script

```text
src/plot_humanization_results.py
```

## Command

```powershell
python src/plot_humanization_results.py
```

## Generated Figures

```text
results/humanization_detector_curves.png
results/mean_humanization_detection_curve.png
results/humanization_detector_disagreement.png
results/detector_survival_curve.png
```

## Status

**COMPLETE**

---

# 19. Phase 7 — Feature / Detection Correlation

## Script

```text
src/phase7_feature_detection_correlation.py
```

Initial execution produced:

```text
ModuleNotFoundError:
No module named 'statsmodels'
```

## Resolution

The missing dependency was addressed and the script was rerun successfully.

## Important Methodological Observation

The aggregate analysis contains only six humanization levels.

Therefore:

```text
n = 6
```

for aggregate level correlations.

These results are descriptive and are weaker than the later individual trajectory analysis.

## Output

```text
results/phase7_feature_detection_correlations.csv
```

---

# 20. Phase 7 — Individual Feature Changes

## Script

```text
src/phase7_individual_feature_changes.py
```

## Command

```powershell
python src/phase7_individual_feature_changes.py
```

## Data

```text
Feature rows: 6000
Original texts: 1000
Modified texts: 5000
Matched individual trajectories: 5000
```

## Strongest Changes

```text
stopword_ratio              rho = -0.64008

noun_ratio                  rho =  0.54096

modifier_ratio              rho =  0.44535

repetition_ratio            rho = -0.40394

type_token_ratio            rho =  0.40393

auxiliary_ratio             rho = -0.40195

verb_ratio                  rho = -0.40058

proper_noun_ratio           rho =  0.38372

object_ratio                rho =  0.28617

preposition_ratio           rho = -0.27399
```

## Outputs

```text
results/phase7_individual_feature_changes.csv
results/phase7_individual_feature_summary.csv
results/phase7_feature_changes_by_level.csv
```

---

# 21. Phase 7 — Feature / Detector Relationship

## Script

```text
src/phase7_feature_detector_relationship.py
```

## Command

```powershell
python src/phase7_feature_detector_relationship.py
```

The analysis uses within-humanization-level correlations.

This reduces confounding caused by simply increasing humanization level.

## Strong Relationships

```text
avg_word_length
max_dependency_depth
word_length_std
proper_noun_ratio
avg_dependency_depth
punctuation_density
preposition_ratio
auxiliary_ratio
prepositional_modifier_ratio
```

## Outputs

```text
results/phase7_feature_detector_relationships.csv
results/phase7_feature_detector_relationships_by_level.csv
```

---

# 22. Phase 7 — Multivariate Model

## Script

```text
src/phase7_multivariate_model.py
```

## Command

```powershell
python src/phase7_multivariate_model.py
```

## Data

```text
5000 usable rows
30 feature-change variables
```

## Cross-Validation

```text
Fold 1:  0.0391
Fold 2:  0.0097
Fold 3:  0.0208
Fold 4: -0.0099
Fold 5: -0.0039

Mean R²: 0.0112
Std R² : 0.0176
```

## Training Performance

```text
Training R² : 0.0602
Training MAE: 0.2170
CV R²       : 0.0112
```

## Interpretation

The low cross-validation R² indicates that the feature changes alone do not strongly predict detector probability.

This prevents overclaiming a simple one-feature explanation.

---

# 23. Phase 7 — Multivariate Feature Importance

Strong permutation-importance features included:

```text
noun_ratio_change
proper_noun_ratio_change
adjective_ratio_change
adverb_ratio_change
verb_ratio_change
auxiliary_ratio_change
max_dependency_depth_change
pronoun_ratio_change
avg_word_length_change
humanization_level
```

Outputs:

```text
results/phase7_multivariate_coefficients.csv
results/phase7_multivariate_permutation_importance.csv
results/phase7_multivariate_predictions.csv
results/phase7_multivariate_summary.csv
```

---

# 24. Phase 7 — Cross-Detector Analysis

## Initial Problem

The cross-detector script reported:

```text
Missing individual LR/SVM detector probability columns.
```

Available data initially contained:

```text
linguistic_ai_probability
```

but not:

```text
lr_ai_probability
svm_ai_probability
```

## Diagnosis

The individual detector predictions had been generated but had not yet been merged into the Phase 7 individual feature dataset.

---

# 25. Phase 7 — Detector Prediction Update

The detector pipeline was updated to save:

```text
results/humanization_detector_individual_predictions.csv
```

with:

```text
original_id
humanization_level
actual_edit_percentage
lr_prediction
lr_ai_probability
svm_prediction
svm_ai_probability
```

The updated detector run successfully generated:

```text
6000 rows
```

---

# 26. Phase 7 — Detector Prediction Merge

## Script

```text
src/merge_phase7_detector_predictions.py
```

## Command

```powershell
python src/merge_phase7_detector_predictions.py
```

## Results

```text
Feature rows: 5000
Detector rows: 6000
Merged rows: 5000
```

Detector columns became available:

```text
linguistic_ai_probability
lr_prediction
lr_ai_probability
svm_prediction
svm_ai_probability
```

## Output

```text
results/phase7_cross_detector_dataset.csv
```

Rows by level:

```text
0.1    1000
0.2    1000
0.3    1000
0.4    1000
0.5    1000
```

---

# 27. Phase 7 — Research Contribution Ranking

## Script

```text
src/phase7_research_contribution_ranking.py
```

The ranking combines evidence from:

```text
mean feature change

feature/edit correlation

linguistic detector relationship

TF-IDF LR relationship

TF-IDF SVM relationship

mean detector strength
```

## Evidence Tiers

```text
Tier 1 - Strong:     5 features
Tier 2 - Moderate:  20 features
Tier 3 - Weak:      13 features
```

## Top Research Candidates

```text
1. stopword_ratio
2. word_length_std
3. noun_ratio
4. auxiliary_ratio
5. avg_word_length
6. object_ratio
7. proper_noun_ratio
8. avg_dependency_depth
9. preposition_ratio
10. type_token_ratio
```

## Output

```text
results/phase7_research_contribution_ranking.csv
```

---

# 28. Phase 7 — Final Figures

## Script

```text
src/phase7_final_figures.py
```

## Command

```powershell
python src/phase7_final_figures.py
```

## Generated Figures

```text
results/phase7_figure1_detector_collapse.png
results/phase7_figure2_feature_detector_heatmap.png
results/phase7_figure3_feature_evidence_ranking.png
results/phase7_figure5_mean_detector_collapse.png
results/phase7_figure6_detector_disagreement_range.png
```

## Figure Index

```text
results/phase7_final_figure_index.csv
```

---

# 29. Phase 8 — Multi-Seed Robustness

## Script

```text
src/phase8_multiseed_robustness.py
```

## Command

```powershell
python src/phase8_multiseed_robustness.py
```

## Seeds

```text
13
21
42
77
123
```

Each seed used:

```text
Training: 32000
Testing:   8000
```

---

# 30. Phase 8 — Multi-Seed Results

## Logistic Regression

| Level | Mean detection |     SD |
| ----: | -------------: | -----: |
|   0.0 |         94.66% | 0.568% |
|   0.1 |         88.80% | 0.495% |
|   0.2 |         74.98% | 0.811% |
|   0.3 |         48.92% | 0.920% |
|   0.4 |         22.76% | 0.666% |
|   0.5 |         13.96% | 0.839% |

## SVM

| Level | Mean detection |     SD |
| ----: | -------------: | -----: |
|   0.0 |         98.06% | 0.568% |
|   0.1 |         94.38% | 0.554% |
|   0.2 |         73.82% | 1.519% |
|   0.3 |         40.00% | 1.974% |
|   0.4 |         18.28% | 1.152% |
|   0.5 |         10.24% | 0.910% |

Outputs:

```text
results/phase8_multiseed_results.csv
results/phase8_multiseed_summary.csv
results/phase8_collapse_stability.csv
```

---

# 31. Phase 8 — Collapse Stability

## Script

```text
src/phase8_collapse_stability.py
```

## Logistic Regression

```text
Mean collapse:      31.72%
Median collapse:    29.81%
Std:                 4.27%
Min:                29.81%
Max:                39.35%
Modal level:        29.81%
Modal proportion:      80%
```

## SVM

```text
Mean collapse:      29.81%
Median collapse:    29.81%
Std:                  0.00%
Min:                29.81%
Max:                29.81%
Modal level:        29.81%
Modal proportion:     100%
```

Outputs:

```text
results/phase8_collapse_stability_summary.csv
results/phase8_collapse_level_frequency.csv
```

---

# 32. Phase 8 — Statistical Sensitivity

## Script

```text
src/phase8_statistical_sensitivity.py
```

## Command

```powershell
python src/phase8_statistical_sensitivity.py
```

Three areas were tested:

```text
1. Alternative collapse thresholds
2. Feature/edit correlations
3. Direction and ranking stability
```

---

# 33. Phase 8 — Alternative Collapse Thresholds

Thresholds tested:

```text
0.60
0.55
0.50
0.45
0.40
```

## Sensitivity Summary

| Detector   |    Min |    Max |   Mean |
| ---------- | -----: | -----: | -----: |
| Linguistic |  9.85% | 39.35% | 23.02% |
| LR         | 29.81% | 39.35% | 33.63% |
| SVM        | 29.81% | 39.35% | 31.72% |

Interpretation:

The precise threshold changes the measured collapse point, but the overall degradation remains.

---

# 34. Phase 8 — Feature/Edit Correlation Sensitivity

Strongest feature/edit relationships:

```text
stopword_ratio       -0.640079
noun_ratio            0.540959
modifier_ratio        0.445349
repetition_ratio     -0.403949
type_token_ratio      0.403934
auxiliary_ratio      -0.401948
verb_ratio           -0.400589
proper_noun_ratio     0.383727
object_ratio          0.286172
preposition_ratio    -0.273988
```

All were evaluated using:

```text
n = 5000
```

---

# 35. Phase 8 — Feature Direction Stability

Features maintaining consistent direction across all five modified levels included:

```text
repetition_ratio
type_token_ratio
subordinator_ratio
punctuation_density
auxiliary_ratio
number_ratio
subject_ratio
avg_dependency_depth
proper_noun_ratio
uppercase_density
noun_ratio
determiner_ratio
```

This supports systematic feature trajectories.

---

# 36. Phase 8 — Cross-Seed Feature Stability

Multiple features appeared consistently among top-ranked features across all five seeds.

Examples:

```text
avg_dependency_depth
avg_word_length
preposition_ratio
pronoun_ratio
adverb_ratio
repetition_ratio
max_dependency_depth
prepositional_modifier_ratio
stopword_ratio
auxiliary_ratio
type_token_ratio
```

This provides evidence that the feature findings are not entirely dependent on one training seed.

---

# 37. Phase 8 — Final Validation Summary

## Script

```text
src/phase8_final_validation_summary.py
```

## Command

```powershell
python src/phase8_final_validation_summary.py
```

## Main Conclusions

### 1. Detector disagreement

Detector disagreement is substantial, particularly between linguistic and TF-IDF detector families.

### 2. Progressive degradation

Humanization produces a strong and reproducible decline in AI detection.

### 3. TF-IDF collapse

TF-IDF detector collapse occurs in the measured approximately 30–40% editing region, with the primary experiments crossing below 50% at approximately 29.81%.

### 4. Robustness

The degradation pattern remains across five random seeds.

### 5. Linguistic changes

Several linguistic features show consistent trajectories under humanization.

### 6. Feature robustness

Multiple Phase 7 candidates remain stable across different training seeds.

### 7. Sensitivity

Sensitivity analysis changes the precise measured collapse point but does not eliminate the degradation pattern.

### 8. Overall contribution

The strongest contribution is not a single universal collapse threshold.

It is evidence that:

> controlled humanization progressively degrades detector performance, and the degradation is associated with reproducible linguistic changes.

Output:

```text
results/phase8_final_validation_summary.csv
```

---

# 38. Important Implementation Issues Encountered

## Issue 1 — Missing statsmodels

Error:

```text
ModuleNotFoundError:
No module named 'statsmodels'
```

Resolution:

The missing dependency was addressed and the affected analysis was rerun successfully.

---

## Issue 2 — Missing Individual LR/SVM Probabilities

The cross-detector analysis initially failed because:

```text
lr_ai_probability
svm_ai_probability
```

were absent from the Phase 7 feature-change dataset.

Resolution:

1. Updated the detector prediction pipeline.
2. Saved individual detector predictions.
3. Created a merge script.
4. Generated:

```text
results/phase7_cross_detector_dataset.csv
```

The cross-detector analysis could then use all three detector families.

---

# 39. Phase 9 — Reusable Detector Models

After completing the research experiments, the project was extended with an application layer.

The purpose of this phase was to convert the trained research detectors into reusable models that can be loaded later without retraining.

## Script

```text
src/train_and_save_detector_models.py
```

## Command

```powershell
python src/train_and_save_detector_models.py
```

## Execution

```text
PHASE 9 — TRAINING REUSABLE DETECTOR MODELS

Loading training dataset...
Rows: 40000
Training rows: 32000
Testing rows: 8000

Building TF-IDF model...
Training Logistic Regression...
Training Linear SVM...

Loading linguistic features...
Training linguistic detector...

Saving models...
```

## Saved Models

```text
models/linear_svm.joblib
models/linguistic_detector.joblib
models/linguistic_features.joblib
models/linguistic_scaler.joblib
models/logistic_regression.joblib
models/tfidf_vectorizer.joblib
```

## Status

**COMPLETE**

---

# 40. Phase 9 — Interactive Detector Application

## Script

```text
src/detector_app.py
```

The application is implemented using Streamlit.

It allows the user to:

```text
1. Enter a paragraph/text.
2. Run the saved detector models.
3. Obtain detector predictions.
4. Compare detector-family outputs.
5. View the combined/panel interpretation.
```

The application was successfully launched and verified in the browser.

---

## Important Execution Note

Running:

```powershell
python src/detector_app.py
```

produces Streamlit warnings because the file is being executed as a normal Python script.

The correct command is:

```powershell
streamlit run src/detector_app.py
```

The warnings observed during direct execution included:

```text
missing ScriptRunContext
Session state does not function when running a script without streamlit run
```

These warnings are expected when Streamlit is launched incorrectly.

The application itself was subsequently confirmed to work through the Streamlit interface.

## Status

**COMPLETE**

---

# 41. Phase 9 — Application Validation

## Script

```text
src/phase9_application_validation.py
```

## Command

```powershell
python src/phase9_application_validation.py
```

## Dataset

```text
Total research rows: 40000
Validation samples: 200
```

The validation process loaded:

```text
TF-IDF vectorizer
Logistic Regression
Linear SVM
linguistic detector
linguistic feature configuration
linguistic scaler
```

spaCy was also loaded successfully.

The validation processed:

```text
200 / 200 samples
```

---

# 42. Phase 9 — Application Validation Results

Performance on known research samples:

| Detector                   | Accuracy | Precision | Recall |     F1 |
| -------------------------- | -------: | --------: | -----: | -----: |
| TF-IDF Logistic Regression |   0.9500 |    0.9327 | 0.9700 | 0.9510 |
| TF-IDF Linear SVM          |   1.0000 |    1.0000 | 1.0000 | 1.0000 |
| Linguistic Detector        |   0.5450 |    0.5238 | 0.9900 | 0.6851 |
| Panel                      |   0.9650 |    0.9346 | 1.0000 | 0.9662 |

## Confusion Matrices

| Detector                   | True Human → Human | True Human → AI | True AI → Human | True AI → AI |
| -------------------------- | -----------------: | --------------: | --------------: | -----------: |
| TF-IDF Logistic Regression |                 93 |               7 |               3 |           97 |
| TF-IDF Linear SVM          |                100 |               0 |               0 |          100 |
| Linguistic Detector        |                 10 |              90 |               1 |           99 |
| Panel                      |                 93 |               7 |               0 |          100 |

## Outputs

```text
results/phase9_application_validation_predictions.csv
results/phase9_application_validation_metrics.csv
results/phase9_application_validation_confusion_matrices.csv
```

## Interpretation

The saved models can successfully be loaded and used for inference.

The TF-IDF detectors perform strongly on the known research validation samples.

The linguistic detector has substantially lower accuracy and precision but very high AI recall.

The combined panel achieves:

```text
Accuracy:  96.50%
Precision: 93.46%
Recall:    100.00%
F1:        96.62%
```

These are validation results on known research samples and should not be interpreted as universal real-world AI detector accuracy.

## Status

**COMPLETE**

---

# 43. Phase 9 — Application Scope

The interactive detector is an application of the research models.

It is not the primary scientific contribution.

The application exists to demonstrate that the trained research models can be:

```text
trained
    ↓
saved
    ↓
reloaded
    ↓
used for inference
    ↓
presented through an interactive interface
```

The research contribution remains the controlled humanization experiment and its robustness/linguistic analysis.

---

# 44. Phase 10 — Final Project Audit

The final phase performs a structural audit of the completed repository.

## Objective

Verify that:

* expected Phase 5–9 scripts exist,
* important outputs exist,
* research figures exist,
* saved models exist,
* documentation exists,
* application components exist,
* and no key implementation artifact is missing.

## Final Audit Result

```text
PROJECT STATUS: COMPLETE
Missing key outputs: 0
```

The final audit confirms the presence of the expected implementation and research outputs.

---

# 45. Final Project Inventory

The completed project contains approximately:

```text
Python source scripts:     45
CSV result files:          79
Research figures:          29
Saved models:               6
```

Documentation includes:

```text
README.md
AI_TEXT_DETECTOR_RESEARCH_REPORT.md
research_experiment_log.md
```

The project therefore contains:

```text
Research implementation
+
Research results
+
Figures
+
Reusable models
+
Interactive application
+
Application validation
+
Experiment log
+
Research report
+
Final audit
```

---

# 46. Major Result Table

The central humanization result is:

| Actual edit | Linguistic |    LR |   SVM |
| ----------: | ---------: | ----: | ----: |
|       0.00% |      64.0% | 94.9% | 98.9% |
|       9.85% |      58.8% | 89.2% | 95.3% |
|      19.85% |      52.8% | 74.5% | 74.3% |
|      29.81% |      50.1% | 48.2% | 40.2% |
|      39.35% |      46.5% | 22.1% | 18.3% |
|      43.70% |      46.1% | 13.7% |  9.9% |

---

# 47. Central Feature Table

| Feature              | Spearman with edit |
| -------------------- | -----------------: |
| stopword_ratio       |             -0.640 |
| noun_ratio           |             +0.541 |
| modifier_ratio       |             +0.445 |
| repetition_ratio     |             -0.404 |
| type_token_ratio     |             +0.404 |
| auxiliary_ratio      |             -0.402 |
| verb_ratio           |             -0.401 |
| proper_noun_ratio    |             +0.384 |
| object_ratio         |             +0.286 |
| preposition_ratio    |             -0.274 |
| word_length_std      |             +0.260 |
| avg_dependency_depth |             -0.246 |

---

# 48. Central Robustness Table

| Detector            | Mean collapse |   SD | Modal level |
| ------------------- | ------------: | ---: | ----------: |
| Logistic Regression |        31.72% | 4.27 |      29.81% |
| Linear SVM          |        29.81% | 0.00 |      29.81% |

---

# 49. Important Research Interpretation

The central result should be communicated carefully.

The project does **not** establish:

```text
"All AI detectors fail at exactly 30% humanization."
```

Instead, the defensible conclusion is:

```text
Controlled humanization produces progressive detector degradation.

The degradation is reproducible across training seeds.

The degradation differs between detector families.

The degradation is associated with systematic linguistic changes.

The exact measured collapse point depends on the operational threshold
and experimental setup.
```

---

# 50. Files Generated Across the Project

## Dataset Files

```text
data/length_controlled_sample.csv
data/humanization_dataset.csv
```

## Feature Files

```text
results/lexical_features.csv
results/syntactic_features.csv
results/humanization_linguistic_results.csv
```

## Phase 5

```text
results/disagreement_group_feature_summary.csv
results/disagreement_feature_tests.csv
results/disagreement_groups_with_features.csv
```

## Phase 6

```text
results/humanization_detector_results.csv
results/humanization_detector_individual_predictions.csv
results/humanization_linguistic_detector_results.csv
results/humanization_linguistic_predictions.csv
results/combined_humanization_results.csv
results/humanization_collapse_summary.csv
```

## Phase 7

```text
results/phase7_feature_detection_correlations.csv
results/phase7_individual_feature_changes.csv
results/phase7_individual_feature_summary.csv
results/phase7_feature_changes_by_level.csv
results/phase7_feature_detector_relationships.csv
results/phase7_feature_detector_relationships_by_level.csv
results/phase7_multivariate_coefficients.csv
results/phase7_multivariate_permutation_importance.csv
results/phase7_multivariate_predictions.csv
results/phase7_multivariate_summary.csv
results/phase7_cross_detector_dataset.csv
results/phase7_research_contribution_ranking.csv
results/phase7_final_figure_index.csv
```

## Phase 8

```text
results/phase8_multiseed_results.csv
results/phase8_multiseed_summary.csv
results/phase8_collapse_stability.csv
results/phase8_collapse_stability_summary.csv
results/phase8_collapse_level_frequency.csv
results/phase8_threshold_sensitivity.csv
results/phase8_correlation_sensitivity.csv
results/phase8_direction_stability.csv
results/phase8_sensitivity_summary.csv
results/phase8_final_validation_summary.csv
```

## Phase 9

```text
results/phase9_application_validation_predictions.csv
results/phase9_application_validation_metrics.csv
results/phase9_application_validation_confusion_matrices.csv
```

## Models

```text
models/linear_svm.joblib
models/linguistic_detector.joblib
models/linguistic_features.joblib
models/linguistic_scaler.joblib
models/logistic_regression.joblib
models/tfidf_vectorizer.joblib
```

---

# 51. Main Figures

## Phase 6

```text
humanization_detector_curves.png
mean_humanization_detection_curve.png
humanization_detector_disagreement.png
detector_survival_curve.png
```

## Phase 7

```text
phase7_figure1_detector_collapse.png
phase7_figure2_feature_detector_heatmap.png
phase7_figure3_feature_evidence_ranking.png
phase7_figure5_mean_detector_collapse.png
phase7_figure6_detector_disagreement_range.png
```

---

# 52. Recommended Execution Order

If reproducing the complete research pipeline:

```text
1. Prepare dataset

2. Extract lexical features

3. Extract syntactic features

4. Run baseline detectors

5. Run baseline evaluation

6. Run detector disagreement analysis

7. Run disagreement feature analysis

8. Create humanization dataset

9. Run TF-IDF humanization detectors

10. Extract humanization linguistic features

11. Run linguistic humanization detector

12. Run combined humanization analysis

13. Generate Phase 6 figures

14. Run Phase 7 aggregate feature analysis

15. Run Phase 7 individual feature trajectories

16. Run feature-detector relationships

17. Run multivariate model

18. Save individual LR/SVM predictions

19. Merge Phase 7 detector predictions

20. Run cross-detector analysis

21. Run research contribution ranking

22. Generate final Phase 7 figures

23. Run multi-seed robustness

24. Run collapse stability

25. Run sensitivity analysis

26. Run final validation summary

27. Train and save reusable detector models

28. Launch interactive detector application

29. Run application validation

30. Run final project audit
```

---

# 53. Reproducibility Principles

The project uses:

* fixed random seeds for primary experiments,
* stratified train/test splitting,
* identical detector configurations across humanization levels,
* controlled humanization levels,
* individual text trajectories,
* within-level correlation analysis,
* five-seed robustness testing,
* threshold sensitivity analysis,
* saved reusable model artifacts,
* explicit application validation,
* final project auditing.

These design choices reduce the risk that the main conclusion depends on a single experimental configuration.

---

# 54. Final Research Statement

The completed experiments support the following statement:

> **Under the controlled experimental conditions of this study, progressive humanization of AI-generated text produces a reproducible decline in AI-text detector performance. The degradation differs across detector families and is associated with systematic changes in lexical and syntactic features. Multi-seed and sensitivity analyses support the robustness of the overall degradation pattern while indicating that any exact numerical collapse threshold is dependent on the operational definition and experimental setup.**

---

# 55. Final Project Status

```text
╔══════════════════════════════════════════════╗
║       AI TEXT DETECTOR RESEARCH              ║
║                                              ║
║  Phase 1 — COMPLETE                    ✓     ║
║  Phase 2 — COMPLETE                    ✓     ║
║  Phase 3 — COMPLETE                    ✓     ║
║  Phase 4 — COMPLETE                    ✓     ║
║  Phase 5 — COMPLETE                    ✓     ║
║  Phase 6 — COMPLETE                    ✓     ║
║  Phase 7 — COMPLETE                    ✓     ║
║  Phase 8 — COMPLETE                    ✓     ║
║  Phase 9 — COMPLETE                    ✓     ║
║  Phase 10 — COMPLETE                   ✓     ║
║                                              ║
║  Research Pipeline       COMPLETE       ✓    ║
║  Robustness Validation   COMPLETE       ✓    ║
║  Application             COMPLETE       ✓    ║
║  Documentation           COMPLETE       ✓    ║
║  Final Audit             COMPLETE       ✓    ║
╚══════════════════════════════════════════════╝
```

## Final Status

**EXPERIMENTAL IMPLEMENTATION: COMPLETE**

**ROBUSTNESS VALIDATION: COMPLETE**

**APPLICATION IMPLEMENTATION: COMPLETE**

**APPLICATION VALIDATION: COMPLETE**

**RESEARCH SYNTHESIS: COMPLETE**

**DOCUMENTATION: COMPLETE**

**FINAL AUDIT: COMPLETE**

---

# END OF EXPERIMENT LOG
