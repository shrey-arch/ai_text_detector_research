# AI Text Detector Research

## Controlled Humanization, Detector Disagreement, Linguistic Feature Analysis, Robustness Validation, and Application

> **Research Report / Complete Project Documentation**
>
> **Project Status:** COMPLETE  
> **Experimental Pipeline:** Phases 1–8 complete  
> **Application Layer:** Phase 9 complete  
> **Final Audit:** Phase 10 complete  
> **Primary Objective:** Investigate how AI-text detectors behave under controlled humanization, whether different detector families disagree, and whether detector degradation is associated with reproducible linguistic changes.

---

# Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Research Problem](#2-research-problem)
3. [Research Question](#3-research-question)
4. [Research Objectives](#4-research-objectives)
5. [Overall Experimental Pipeline](#5-overall-experimental-pipeline)
6. [Dataset](#6-dataset)
7. [Detector Families](#7-detector-families)
8. [Phase 1–4 — Experimental Foundation](#8-phase-14--experimental-foundation)
9. [Phase 5 — Detector Disagreement](#9-phase-5--detector-disagreement)
10. [Phase 6 — Controlled Humanization](#10-phase-6--controlled-humanization)
11. [Phase 7 — Linguistic Feature and Detector Analysis](#11-phase-7--linguistic-feature-and-detector-analysis)
12. [Phase 8 — Robustness and Statistical Validation](#12-phase-8--robustness-and-statistical-validation)
13. [Phase 9 — Interactive Detector Application](#13-phase-9--interactive-detector-application)
14. [Phase 10 — Final Project Audit](#14-phase-10--final-project-audit)
15. [Key Experimental Results](#15-key-experimental-results)
16. [Research Contribution](#16-research-contribution)
17. [Scientific Interpretation](#17-scientific-interpretation)
18. [Limitations](#18-limitations)
19. [Threats to Validity](#19-threats-to-validity)
20. [Reproducibility](#20-reproducibility)
21. [Generated Research Outputs](#21-generated-research-outputs)
22. [Project Structure](#22-project-structure)
23. [One-Minute Guide Explanation](#23-one-minute-guide-explanation)
24. [Possible Questions from the Guide](#24-possible-questions-from-the-guide)
25. [Future Research](#25-future-research)
26. [Final Conclusion](#26-final-conclusion)

---

# 1. Executive Summary

AI-generated text detection is commonly treated as a binary classification problem:

> **Is this text AI-generated or human-written?**

However, real-world text may exist on a continuum.

A text can begin as AI-generated and subsequently undergo increasing amounts of human modification. As this happens, the textual characteristics used by AI detectors may change.

This project investigates that problem experimentally.

The research pipeline evaluates three detector families:

1. **TF-IDF Logistic Regression**
2. **TF-IDF Linear SVM**
3. **Linguistic-feature Logistic Regression**

The project first investigates detector disagreement, then introduces controlled progressive humanization of AI-generated text. Detector performance is measured at increasing modification levels, while linguistic features are tracked simultaneously.

The analysis is subsequently extended through:

- individual feature trajectories,
- within-humanization-level correlations,
- multivariate modeling,
- cross-detector analysis,
- research-feature ranking,
- multi-seed robustness,
- collapse-point stability,
- threshold sensitivity,
- feature-direction stability,
- and application validation.

The central empirical observation is:

> **Controlled humanization produces a progressive and reproducible degradation in AI-text detection, and the degradation is associated with measurable changes in lexical and syntactic properties.**

The study does **not** claim a universal humanization percentage at which every AI detector fails.

Instead, the strongest conclusion is that detector performance changes systematically as AI-generated text is progressively modified.

---

# 2. Research Problem

Most AI-text detection evaluations focus on whether a detector can classify relatively clean AI-generated text against human-written text.

This creates an important research gap.

In practice, AI-generated text may be:

- lightly edited,
- paraphrased,
- partially rewritten,
- grammatically modified,
- lexically modified,
- or substantially humanized.

Therefore, a detector's performance may change as the text moves away from its original generated form.

The project investigates this transition experimentally.

The research moves through the following progression:

```text
Baseline Detection
        ↓
Detector Disagreement
        ↓
Controlled Humanization
        ↓
Detector Degradation
        ↓
Linguistic Feature Trajectories
        ↓
Feature–Detector Relationships
        ↓
Multivariate Analysis
        ↓
Cross-Detector Analysis
        ↓
Multi-Seed Robustness
        ↓
Sensitivity Analysis
        ↓
Application Validation
        ↓
Final Research Contribution
````

---

# 3. Research Question

## Primary Research Question

> **How does progressive humanization of AI-generated text affect AI-text detector performance, and which linguistic changes are associated with the observed degradation?**

## Secondary Questions

### RQ1 — Detector disagreement

Do different detector families make different decisions on the same texts?

### RQ2 — Humanization degradation

Does increasing humanization progressively reduce AI detection?

### RQ3 — Detector-family differences

Do statistical/lexical detectors and linguistic-feature detectors degrade at the same rate?

### RQ4 — Linguistic changes

Which linguistic features change systematically as humanization increases?

### RQ5 — Feature–detector relationships

Which linguistic changes are associated with detector probability within the same humanization level?

### RQ6 — Robustness

Do the observed degradation patterns remain stable across different training seeds?

### RQ7 — Sensitivity

Does changing the operational definition of detector collapse eliminate the observed degradation pattern?

---

# 4. Research Objectives

The project was designed around the following objectives.

### Objective 1

Build reproducible AI-vs-human baseline detectors.

### Objective 2

Compare multiple detector families rather than relying on one detector.

### Objective 3

Measure disagreement between detector families.

### Objective 4

Construct a controlled humanization dataset.

### Objective 5

Measure detector performance across progressive humanization.

### Objective 6

Identify linguistic features that change during humanization.

### Objective 7

Relate feature changes to detector behavior.

### Objective 8

Test whether the findings survive changes in random seed.

### Objective 9

Test sensitivity to alternative collapse thresholds.

### Objective 10

Build and validate a reusable interactive detector based on the trained research models.

### Objective 11

Produce a reproducible, auditable research package.

---

# 5. Overall Experimental Pipeline

The completed project consists of ten major phases.

| Phase    | Purpose                                | Status   |
| -------- | -------------------------------------- | -------- |
| Phase 1  | Dataset and project foundation         | Complete |
| Phase 2  | Linguistic feature extraction          | Complete |
| Phase 3  | Baseline detector construction         | Complete |
| Phase 4  | Baseline evaluation and preparation    | Complete |
| Phase 5  | Detector disagreement analysis         | Complete |
| Phase 6  | Controlled humanization experiment     | Complete |
| Phase 7  | Feature–detector relationship analysis | Complete |
| Phase 8  | Robustness and statistical validation  | Complete |
| Phase 9  | Interactive detector application       | Complete |
| Phase 10 | Final project audit                    | Complete |

The final research pipeline can therefore be summarized as:

```text
DATA
 │
 ├── AI texts
 └── Human texts
        │
        ▼
BASELINE DETECTORS
 │
 ├── TF-IDF + Logistic Regression
 ├── TF-IDF + Linear SVM
 └── Linguistic-feature detector
        │
        ▼
PHASE 5
Detector disagreement
        │
        ▼
PHASE 6
Controlled humanization
        │
        ├── Detector probabilities
        └── Linguistic features
                │
                ▼
PHASE 7
Feature trajectories
        │
        ├── Within-level correlations
        ├── Multivariate model
        ├── Cross-detector analysis
        └── Feature ranking
                │
                ▼
PHASE 8
Robustness
        │
        ├── 5 random seeds
        ├── Collapse stability
        ├── Threshold sensitivity
        └── Feature-direction stability
                │
                ▼
PHASE 9
Interactive detector
                │
                ▼
PHASE 10
Final audit
```

---

# 6. Dataset

The project uses a length-controlled dataset containing:

* **40,000 total texts**
* **20,000 AI texts**
* **20,000 human texts**

The primary detector experiments use an 80/20 train/test split.

Therefore:

| Dataset component |  Count |
| ----------------- | -----: |
| Total texts       | 40,000 |
| AI texts          | 20,000 |
| Human texts       | 20,000 |
| Training rows     | 32,000 |
| Testing rows      |  8,000 |

The primary split uses stratification by source and a fixed random seed.

---

## 6.1 Controlled Humanization Dataset

The humanization experiment contains:

* **1,000 original AI texts**
* **6,000 total humanization rows**
* **5,000 modified trajectories**

The requested modification levels were:

| Requested level | Mean actual modification |
| --------------: | -----------------------: |
|             0.0 |                    0.00% |
|             0.1 |                    9.85% |
|             0.2 |                   19.85% |
|             0.3 |                   29.81% |
|             0.4 |                   39.35% |
|             0.5 |                   43.70% |

The final level does not reach exactly 50% actual modification because the editing procedure is constrained by the available editable words and transformations.

Consequently, the analysis distinguishes between:

* requested humanization level, and
* measured actual edit percentage.

Where possible, the actual edit percentage is used for interpretation.

---

# 7. Detector Families

Three detector families are evaluated.

---

## 7.1 TF-IDF Logistic Regression

The first detector represents text using TF-IDF features.

Configuration:

* maximum features: **100,000**
* n-gram range: **1–2**
* sublinear TF scaling

The classifier is Logistic Regression.

Labels:

```text
human = 0
AI    = 1
```

---

## 7.2 TF-IDF Linear SVM

The second detector uses the same TF-IDF representation but trains a Linear SVM classifier.

This provides a second lexical/statistical detector using a different classification algorithm.

---

## 7.3 Linguistic Detector

The third detector uses manually defined linguistic features.

The feature set contains **30 variables** covering lexical, part-of-speech, and dependency properties.

### Lexical Features

* type-token ratio
* average word length
* word-length standard deviation
* repetition ratio
* stopword ratio
* punctuation density
* comma density
* question density
* exclamation density
* digit density
* uppercase density

### Part-of-Speech Features

* noun ratio
* verb ratio
* adjective ratio
* adverb ratio
* pronoun ratio
* determiner ratio
* preposition ratio
* conjunction ratio
* subordinator ratio
* auxiliary ratio
* proper-noun ratio
* number ratio

### Dependency / Grammatical Features

* root ratio
* subject ratio
* object ratio
* modifier ratio
* prepositional-modifier ratio
* average dependency depth
* maximum dependency depth

The linguistic detector uses standardized features followed by Logistic Regression.

---

# 8. Phase 1–4 — Experimental Foundation

The first four phases establish the infrastructure required for the main research experiment.

They cover:

* dataset preparation,
* feature extraction,
* detector training,
* baseline evaluation,
* reproducible train/test splitting,
* linguistic feature construction,
* and generation of reusable intermediate datasets.

These phases establish the experimental foundation on which Phases 5–10 operate.

The primary scientific contribution begins with the controlled detector comparison and humanization experiments in Phases 5 and 6.

---

# 9. Phase 5 — Detector Disagreement

Phase 5 investigates whether detector families behave identically on the same texts.

The analysis groups texts according to detector agreement and correctness.

The six research groups identified were:

| Group                      | Texts |
| -------------------------- | ----: |
| AI all correct             | 2,824 |
| Human all correct          | 2,642 |
| Human disagreement correct |   905 |
| AI disagreement correct    |   853 |
| Human detection failure    |   463 |
| AI detection failure       |   331 |

Total matched feature rows:

**8,018 / 8,018**

---

## 9.1 AI: Easy vs Disagreement

The strongest differences included:

* stopword ratio
* type-token ratio
* repetition ratio
* average word length
* auxiliary ratio
* root ratio
* average dependency depth
* determiner ratio
* word-length standard deviation
* subordinator ratio

The major reported differences survived adjusted significance testing.

---

## 9.2 Human: Easy vs Disagreement

The strongest differences included:

* root ratio
* average dependency depth
* type-token ratio
* repetition ratio
* punctuation density
* determiner ratio
* adverb ratio
* maximum dependency depth
* auxiliary ratio
* pronoun ratio

---

## 9.3 Phase 5 Interpretation

The disagreement analysis demonstrates that detector families do not necessarily rely on identical textual evidence.

This motivates the use of multiple detector families throughout the humanization experiment rather than treating one detector as representative of all AI detection systems.

---

# 10. Phase 6 — Controlled Humanization

Phase 6 introduces the main experimental manipulation.

AI-generated texts are progressively modified at predefined levels.

The purpose is to observe whether detector confidence and detection rates change as the text becomes increasingly modified.

---

## 10.1 Humanization Levels

| Requested level | Actual modification |
| --------------: | ------------------: |
|            0.00 |               0.00% |
|            0.10 |               9.85% |
|            0.20 |              19.85% |
|            0.30 |              29.81% |
|            0.40 |              39.35% |
|            0.50 |              43.70% |

---

# 11. Phase 6 — Detector Degradation

The primary humanization results were:

| Actual modification | Linguistic | TF-IDF LR | TF-IDF SVM |
| ------------------: | ---------: | --------: | ---------: |
|               0.00% |      64.0% |     94.9% |      98.9% |
|               9.85% |      58.8% |     89.2% |      95.3% |
|              19.85% |      52.8% |     74.5% |      74.3% |
|              29.81% |      50.1% |     48.2% |      40.2% |
|              39.35% |      46.5% |     22.1% |      18.3% |
|              43.70% |      46.1% |     13.7% |       9.9% |

The overall pattern is clear:

> **Increasing humanization is associated with decreasing AI detection.**

The decline is particularly strong for the TF-IDF detectors.

---

# 12. Detection Collapse

For the primary analysis, "collapse" is operationalized as:

> **The first measured humanization level at which AI detection falls below 50%.**

This is a measured experimental point, not a universal or interpolated threshold.

---

## 12.1 TF-IDF Logistic Regression

First measured level below 50%:

* Requested level: **0.30**
* Actual modification: **29.81%**
* Detection rate: **48.2%**

---

## 12.2 TF-IDF Linear SVM

First measured level below 50%:

* Requested level: **0.30**
* Actual modification: **29.81%**
* Detection rate: **40.2%**

---

## 12.3 Linguistic Detector

First measured level below 50%:

* Requested level: **0.40**
* Actual modification: **39.35%**
* Detection rate: **46.5%**

---

## 12.4 Interpretation

The primary experiment therefore indicates:

> **The TF-IDF detectors enter the sub-50% detection region at approximately 30% measured modification, while the linguistic detector crosses below 50% at approximately 39% measured modification.**

This is an experimental observation for the tested dataset and detector implementations.

It is **not** a universal detector failure threshold.

---

# 13. Phase 6 — Linguistic Feature Trajectories

The linguistic analysis tracks feature changes across the 5,000 modified trajectories.

Important trajectories include:

| Feature                        | Direction |
| ------------------------------ | --------- |
| stopword ratio                 | decreases |
| noun ratio                     | increases |
| modifier ratio                 | increases |
| repetition ratio               | decreases |
| type-token ratio               | increases |
| auxiliary ratio                | decreases |
| verb ratio                     | decreases |
| proper-noun ratio              | increases |
| object ratio                   | increases |
| preposition ratio              | decreases |
| word-length standard deviation | increases |
| average dependency depth       | decreases |

---

## 13.1 Strongest Feature/Edit Associations

| Feature           | Spearman ρ |
| ----------------- | ---------: |
| stopword ratio    |     -0.640 |
| noun ratio        |      0.541 |
| modifier ratio    |      0.445 |
| repetition ratio  |     -0.404 |
| type-token ratio  |      0.404 |
| auxiliary ratio   |     -0.402 |
| verb ratio        |     -0.401 |
| proper-noun ratio |      0.384 |
| object ratio      |      0.286 |
| preposition ratio |     -0.274 |

These relationships are based on the 5,000 modified trajectories.

---

# 14. Phase 7 — Linguistic Feature and Detector Analysis

Phase 7 extends the basic feature analysis in several directions.

The objective is to determine whether feature changes are merely correlated with increasing humanization or whether they also show relationships with detector behavior within comparable humanization levels.

---

# 15. Phase 7 — Within-Level Feature/Detector Relationships

A major methodological improvement was to analyze feature/detector relationships **within each humanization level**.

This reduces the risk that an apparent association is caused simply by both variables changing with increasing humanization.

The strongest consistent within-level relationships with linguistic detector probability included:

* average word length
* maximum dependency depth
* word-length standard deviation
* proper-noun ratio
* average dependency depth
* punctuation density
* preposition ratio
* auxiliary ratio

For example:

**average word length** showed a negative within-level association across all five modified levels.

This provides stronger evidence than relying only on a six-point aggregate correlation.

---

# 16. Phase 7 — Multivariate Analysis

A multivariate regression model was trained using feature changes and humanization level to predict linguistic detector probability.

Results:

| Metric              | Result |
| ------------------- | -----: |
| Training R²         | 0.0602 |
| Training MAE        | 0.2170 |
| Cross-validation R² | 0.0112 |

The low cross-validation R² is scientifically important.

It indicates that the measured individual linguistic changes do **not** provide a highly accurate standalone prediction of detector probability.

Therefore, the project does not claim that one or two linguistic features explain detector failure.

Instead, the evidence supports a more cautious interpretation:

> **Detector degradation is associated with a distributed set of linguistic changes rather than being explained by one dominant feature.**

---

## 16.1 Strongest Multivariate Variables

The strongest permutation-importance variables included:

1. noun ratio change
2. proper-noun ratio change
3. adjective ratio change
4. adverb ratio change
5. verb ratio change
6. auxiliary ratio change
7. maximum dependency depth change
8. pronoun ratio change
9. average word-length change
10. humanization level

These rankings should be interpreted as exploratory evidence of predictive importance, not causal effects.

---

# 17. Phase 7 — Cross-Detector Analysis

The cross-detector dataset combines:

* linguistic detector probability,
* Logistic Regression probability,
* SVM probability,
* individual linguistic feature changes.

This allows detector families to be compared against the same individual humanization trajectories.

The detector families show related but non-identical relationships with linguistic changes.

Common high-value feature candidates include:

* stopword ratio
* word-length standard deviation
* auxiliary ratio
* object ratio
* preposition ratio
* average word length
* noun ratio

This supports the interpretation that different detector families respond differently to the same underlying textual modifications.

---

# 18. Phase 7 — Research Feature Ranking

The synthesis analysis ranked features using evidence from:

* magnitude of humanization-related change,
* correlation with edit level,
* linguistic-detector association,
* Logistic Regression association,
* SVM association,
* cross-detector evidence.

The strongest research candidates were:

| Rank | Feature                        | Evidence |
| ---: | ------------------------------ | -------- |
|    1 | stopword ratio                 | Strong   |
|    2 | word-length standard deviation | Strong   |
|    3 | noun ratio                     | Moderate |
|    4 | auxiliary ratio                | Strong   |
|    5 | average word length            | Moderate |
|    6 | object ratio                   | Strong   |
|    7 | proper-noun ratio              | Moderate |
|    8 | average dependency depth       | Moderate |
|    9 | preposition ratio              | Strong   |
|   10 | type-token ratio               | Moderate |

These evidence tiers prioritize research candidates.

They do not establish causal relationships.

---

# 19. Phase 8 — Robustness and Statistical Validation

Phase 8 tests whether the central findings survive changes in model training seed and analytical assumptions.

Five random seeds were evaluated:

```text
13
21
42
77
123
```

---

# 20. Phase 8 — Multi-Seed Detection Stability

## Logistic Regression

Mean detection rates:

| Modification | Mean detection |
| -----------: | -------------: |
|           0% |         94.66% |
|        9.85% |         88.80% |
|       19.85% |         74.98% |
|       29.81% |         48.92% |
|       39.35% |         22.76% |
|       43.70% |         13.96% |

## SVM

Mean detection rates:

| Modification | Mean detection |
| -----------: | -------------: |
|           0% |         98.06% |
|        9.85% |         94.38% |
|       19.85% |         73.82% |
|       29.81% |         40.00% |
|       39.35% |         18.28% |
|       43.70% |         10.24% |

The progressive degradation pattern remains stable across seeds.

---

# 21. Phase 8 — Collapse Stability

Across five seeds:

## Logistic Regression

* Mean collapse modification: **31.72%**
* Standard deviation: **4.27 percentage points**
* Modal measured collapse level: **29.81%**
* Seeds reaching modal level: **4/5**

## Linear SVM

* Mean collapse modification: **29.81%**
* Standard deviation: **0.00 percentage points**
* Modal measured collapse level: **29.81%**
* Seeds reaching modal level: **5/5**

The robustness analysis therefore provides strong evidence that the observed degradation is not dependent on a single random train/test split.

---

# 22. Phase 8 — Threshold Sensitivity

Alternative detection thresholds were evaluated.

The exact measured collapse location changes according to the threshold, but the overall degradation pattern remains.

| Detector            | Minimum collapse | Maximum collapse |   Mean |
| ------------------- | ---------------: | ---------------: | -----: |
| Linguistic          |            9.85% |           39.35% | 23.02% |
| Logistic Regression |           29.81% |           39.35% | 33.63% |
| SVM                 |           29.81% |           39.35% | 31.72% |

Therefore:

> **The exact numerical collapse threshold is threshold-dependent, but detector degradation itself is robust.**

This is why the project does not claim a universal "humanization percentage at which detectors fail."

---

# 23. Phase 8 — Feature Direction Stability

Several features maintained the same direction across all five humanization levels.

Examples include:

* repetition ratio
* type-token ratio
* subordinator ratio
* punctuation density
* auxiliary ratio
* number ratio
* subject ratio
* average dependency depth
* proper-noun ratio
* uppercase density
* noun ratio
* determiner ratio

This strengthens the interpretation that some feature trajectories are systematic rather than isolated changes at one modification level.

---

# 24. Phase 9 — Interactive Detector Application

After completing the research analysis, the project was extended with an application layer.

The purpose of Phase 9 is not to introduce a new scientific experiment.

Instead, it converts the trained research detectors into a reusable application that can accept a new paragraph and produce detector predictions.

---

## 24.1 Saved Models

The following reusable models were trained and saved:

```text
models/
├── linear_svm.joblib
├── linguistic_detector.joblib
├── linguistic_features.joblib
├── linguistic_scaler.joblib
├── logistic_regression.joblib
└── tfidf_vectorizer.joblib
```

These models allow the application to perform inference without retraining every time it is launched.

---

# 25. Phase 9 — Interactive Application

The application is implemented using Streamlit.

The application accepts user-provided text and evaluates it using the trained detector models.

The application provides an experimental detector panel based on:

* TF-IDF Logistic Regression
* TF-IDF Linear SVM
* Linguistic detector
* combined detector/panel interpretation

The application should be understood as a **research prototype**, not as a universal AI-content oracle.

---

# 26. Phase 9 — Application Validation

The saved models were evaluated on 200 known research samples.

The validation results were:

| Detector                   | Accuracy | Precision | Recall |     F1 |
| -------------------------- | -------: | --------: | -----: | -----: |
| TF-IDF Logistic Regression |   0.9500 |    0.9327 | 0.9700 | 0.9510 |
| TF-IDF Linear SVM          |   1.0000 |    1.0000 | 1.0000 | 1.0000 |
| Linguistic Detector        |   0.5450 |    0.5238 | 0.9900 | 0.6851 |
| Panel                      |   0.9650 |    0.9346 | 1.0000 | 0.9662 |

The confusion matrices were:

| Detector                   | True Human → Human | True Human → AI | True AI → Human | True AI → AI |
| -------------------------- | -----------------: | --------------: | --------------: | -----------: |
| TF-IDF Logistic Regression |                 93 |               7 |               3 |           97 |
| TF-IDF Linear SVM          |                100 |               0 |               0 |          100 |
| Linguistic Detector        |                 10 |              90 |               1 |           99 |
| Panel                      |                 93 |               7 |               0 |          100 |

---

## 26.1 Interpretation

The application validation demonstrates that the saved research models can be loaded and used successfully for inference.

The TF-IDF detectors perform strongly on the known research validation samples.

The linguistic detector behaves differently, showing very high AI recall but substantially lower precision and accuracy.

The panel combines the available detector evidence and achieves:

* **96.5% accuracy**
* **93.46% precision**
* **100% recall**
* **96.62% F1**

However, these results are validation results on known research samples.

They should not be interpreted as evidence of universal real-world detector accuracy.

---

# 27. Phase 10 — Final Project Audit

Phase 10 performs a final structural and reproducibility audit of the project.

The completed project contains:

| Component             |    Count |
| --------------------- | -------: |
| Python source scripts |       45 |
| CSV result files      |       79 |
| Research figures      |       29 |
| Saved reusable models |        6 |
| README                |  Present |
| Research report       |  Present |
| Experiment log        |  Present |
| Final audit           | Complete |

The final audit reports:

```text
PROJECT STATUS: COMPLETE
Missing key outputs: 0
```

The audit confirms the presence of the expected implementation and research outputs for Phases 5–9.

This phase is important because it ensures that the project is not only experimentally complete but also organized and reproducible.

---

# 28. Key Experimental Results

The complete pipeline supports the following major findings.

---

## Finding 1 — Detector disagreement is substantial

Different detector families do not behave identically on the same texts.

The disagreement is particularly apparent between linguistic and TF-IDF detector families.

---

## Finding 2 — Humanization causes progressive detector degradation

All three detector families show declining AI detection as humanization increases.

The decline is particularly strong for the TF-IDF detectors.

---

## Finding 3 — TF-IDF detector collapse occurs around the measured 30% region

Both Logistic Regression and SVM fall below 50% detection at approximately:

**29.81% measured modification**

in the primary experiment.

This observation is highly stable across the multi-seed experiments.

---

## Finding 4 — The linguistic detector degrades more gradually

The linguistic detector remains approximately at or above 50% through the 29.81% level and crosses below 50% at approximately:

**39.35% measured modification**

---

## Finding 5 — Humanization changes multiple linguistic dimensions

The strongest feature trajectories involve:

* stopword usage,
* lexical diversity,
* repetition,
* noun usage,
* verb/auxiliary usage,
* syntactic depth,
* word-length variation.

---

## Finding 6 — No single feature explains detector failure

The multivariate model has low cross-validated explanatory power.

Therefore, the results support a distributed linguistic-change interpretation rather than a single-feature explanation.

---

## Finding 7 — The degradation pattern is robust

Five-seed experiments reproduce the progressive decline.

This substantially strengthens the reliability of the central result.

---

## Finding 8 — The exact threshold is not universal

Sensitivity analysis demonstrates that the precise measured collapse point changes according to the operational detection threshold.

The defensible claim is therefore:

> **Controlled humanization causes reproducible detector degradation, with TF-IDF detectors entering the sub-50% detection region at approximately 30% measured modification in this experimental setup.**

---

# 29. Research Contribution

The primary contribution of this project is a controlled experimental framework for studying AI-detector degradation under progressive humanization.

Instead of treating AI detection solely as a static binary classification task, the study models detection performance across a controlled continuum of humanization.

The research then connects detector degradation with measurable linguistic feature trajectories.

The contribution can therefore be divided into three parts.

---

## 29.1 Experimental Contribution

A controlled humanization framework with:

* predefined modification levels,
* 1,000 original AI texts,
* 6,000 humanization rows,
* 5,000 individual modified trajectories,
* and multiple detector families.

---

## 29.2 Analytical Contribution

A comparison of multiple detector families under the same controlled modification process.

This includes:

* disagreement analysis,
* detector probability analysis,
* within-level correlations,
* multivariate analysis,
* cross-detector analysis,
* multi-seed robustness,
* and threshold sensitivity.

---

## 29.3 Linguistic Contribution

An analysis connecting progressive humanization with measurable changes in lexical and syntactic features.

The strongest candidates include:

* stopword ratio,
* word-length standard deviation,
* noun ratio,
* auxiliary ratio,
* object ratio,
* preposition ratio,
* average word length,
* lexical diversity,
* repetition,
* dependency features.

---

# 30. Scientific Interpretation

The project supports a model in which detector degradation is not caused by a single textual property.

Instead, progressive humanization changes multiple dimensions of text simultaneously.

Conceptually:

```text
Humanization
     │
     ├── lexical changes
     │      ├── stopword usage
     │      ├── lexical diversity
     │      ├── repetition
     │      └── word length
     │
     ├── POS changes
     │      ├── nouns
     │      ├── verbs
     │      ├── auxiliaries
     │      └── modifiers
     │
     └── syntactic changes
            ├── dependency depth
            ├── subjects
            ├── objects
            └── prepositional structures
                    │
                    ▼
          Detector evidence changes
                    │
                    ▼
          AI detection decreases
```

This interpretation is supported by:

* feature trajectories,
* detector correlations,
* multivariate analysis,
* cross-detector comparison,
* and robustness analysis.

However, the multivariate model's low cross-validation R² means that these variables should not be interpreted as a complete causal model.

---

# 31. Important Scientific Qualification

The study does **not** establish:

* a universal humanization threshold,
* a universal detector failure point,
* causality for individual linguistic features,
* or that the tested detectors represent all commercial AI detectors.

The results are specific to:

* the dataset,
* the detector architectures,
* the humanization procedure,
* the linguistic feature extraction pipeline,
* and the experimental thresholds.

The strongest conclusion is therefore about the robust degradation pattern rather than a universal numerical boundary.

---

# 32. Limitations

## 32.1 Humanization Procedure

The humanization process is controlled and algorithmic.

It is therefore not a perfect simulation of unrestricted human editing.

---

## 32.2 Detector Coverage

Only three detector families are evaluated.

The results should not automatically be generalized to every commercial or proprietary AI detector.

---

## 32.3 Dataset Scope

The experiments are based on the project's controlled dataset.

Results may differ for:

* other domains,
* writing styles,
* languages,
* AI models,
* and document types.

---

## 32.4 Limited Humanization Levels

The primary experiment uses six measured levels.

Therefore, exact thresholds between measured levels cannot be inferred without interpolation or additional experiments.

---

## 32.5 Multivariate Explanatory Power

The cross-validated multivariate R² is low.

Consequently, the model should be interpreted as exploratory evidence about feature importance rather than a complete explanatory model of detector behavior.

---

## 32.6 Application Validation

The interactive detector was validated using known research samples.

This demonstrates application functionality and consistency with the trained models, but it does not constitute an independent real-world benchmark.

---

# 33. Threats to Validity

## Internal Validity

The controlled modification procedure improves experimental control but may not perfectly represent real human editing.

---

## External Validity

Results may differ for:

* other datasets,
* languages,
* genres,
* AI generation systems,
* human populations,
* and detector implementations.

---

## Construct Validity

"Humanization" is operationalized through measurable text modifications.

It should not be interpreted as a complete psychological or authorship construct.

---

## Statistical Validity

The project therefore emphasizes:

* repeated seeds,
* within-level associations,
* feature trajectories,
* and sensitivity analyses

rather than relying on one statistical result.

---

# 34. Reproducibility

The project is designed to be reproducible through the Python scripts in:

```text
src/
```

and the generated results in:

```text
results/
```

The project also stores reusable trained models in:

```text
models/
```

The primary environment is a Python virtual environment.

---

## 34.1 Core Experimental Execution

The project contains scripts corresponding to:

```text
Phase 5
→ Detector disagreement

Phase 6
→ Humanization

Phase 7
→ Feature/detector relationships

Phase 8
→ Robustness

Phase 9
→ Application

Phase 10
→ Final audit
```

The exact commands and execution history are documented separately in:

```text
research_experiment_log.md
```

---

# 35. Generated Research Outputs

The project generates a large collection of CSV datasets, summaries, predictions, figures, and model files.

Important Phase 7 figures include:

```text
results/
├── phase7_figure1_detector_collapse.png
├── phase7_figure2_feature_detector_heatmap.png
├── phase7_figure3_feature_evidence_ranking.png
├── phase7_figure5_mean_detector_collapse.png
└── phase7_figure6_detector_disagreement_range.png
```

Additional Phase 6 figures include:

```text
results/
├── humanization_detector_curves.png
├── mean_humanization_detection_curve.png
├── humanization_detector_disagreement.png
└── detector_survival_curve.png
```

Phase 8 outputs include:

```text
results/
├── phase8_multiseed_results.csv
├── phase8_multiseed_summary.csv
├── phase8_collapse_stability.csv
├── phase8_collapse_stability_summary.csv
├── phase8_threshold_sensitivity.csv
├── phase8_correlation_sensitivity.csv
├── phase8_direction_stability.csv
└── phase8_final_validation_summary.csv
```

Phase 9 outputs include:

```text
results/
├── phase9_application_validation_predictions.csv
├── phase9_application_validation_metrics.csv
└── phase9_application_validation_confusion_matrices.csv
```

---

# 36. Project Structure

The important project components are organized as follows:

```text
AI_TEXT_DETECTOR_RESEARCH/
│
├── data/
│   ├── length_controlled_sample.csv
│   └── humanization_dataset.csv
│
├── models/
│   ├── linear_svm.joblib
│   ├── linguistic_detector.joblib
│   ├── linguistic_features.joblib
│   ├── linguistic_scaler.joblib
│   ├── logistic_regression.joblib
│   └── tfidf_vectorizer.joblib
│
├── results/
│   ├── Phase 5 outputs
│   ├── Phase 6 outputs
│   ├── Phase 7 outputs
│   ├── Phase 8 outputs
│   ├── Phase 9 outputs
│   └── Phase 10 audit
│
├── src/
│   ├── Phase 5 scripts
│   ├── Phase 6 scripts
│   ├── Phase 7 scripts
│   ├── Phase 8 scripts
│   ├── Phase 9 scripts
│   └── phase10_final_project_audit.py
│
├── README.md
├── AI_TEXT_DETECTOR_RESEARCH_REPORT.md
└── research_experiment_log.md
```

---

# 37. One-Minute Guide Explanation

If the project needs to be explained quickly to a research guide, the following summary can be used.

> **This project investigates whether AI-text detectors remain reliable when AI-generated text is progressively humanized.**
>
> We first built multiple detector families: TF-IDF Logistic Regression, TF-IDF Linear SVM, and a linguistic-feature detector.
>
> We then studied where these detectors disagree and which linguistic features distinguish agreement and disagreement cases.
>
> Next, we created a controlled humanization dataset containing 1,000 original AI texts and progressively modified versions.
>
> As humanization increased, AI detection consistently decreased. The two TF-IDF detectors crossed below 50% detection at approximately 29.81% measured modification, while the linguistic detector crossed below 50% at approximately 39.35%.
>
> We then analyzed the linguistic changes responsible for these trajectories. Features such as stopword ratio, noun ratio, lexical diversity, repetition, auxiliary usage, word-length variation, and dependency structure showed systematic changes.
>
> We extended the analysis using within-level correlations, multivariate modeling, and cross-detector comparisons.
>
> Finally, we repeated the detector experiment across five random seeds and performed threshold sensitivity analysis. The overall degradation pattern remained stable.
>
> We also converted the trained models into an interactive detector application and validated the saved models on known research samples.
>
> Therefore, the main contribution is not a claim that all AI detectors fail at one exact percentage. The contribution is evidence that **controlled humanization produces reproducible detector degradation and that this degradation is associated with systematic linguistic changes.**

---

# 38. Possible Questions from the Guide

## Q1. Why use multiple detectors?

Because a single detector may capture only one type of textual signal.

Using TF-IDF and linguistic-feature detectors allows detector-family differences and disagreement to be studied.

---

## Q2. Why is the 30% collapse point important?

It is the first measured humanization level at which both TF-IDF detectors fall below 50% AI detection in the primary experiment.

It is therefore an empirical observation rather than a universal threshold.

---

## Q3. Why don't you call 29.81% a universal threshold?

Because:

* it is based on one dataset,
* only six humanization levels were tested,
* the detector architectures are specific,
* and sensitivity analysis shows that changing the threshold changes the measured collapse point.

---

## Q4. Which feature is most important?

The strongest overall feature/edit association is:

**stopword ratio, ρ = -0.640**

However, this does not mean stopword ratio alone causes detector failure.

The evidence suggests a distributed set of linguistic changes.

---

## Q5. Did the results survive different random seeds?

Yes.

Five seeds were tested:

```text
13, 21, 42, 77, 123
```

The progressive degradation remained stable.

---

## Q6. Did the multivariate model explain detector behavior completely?

No.

The cross-validation R² was only:

**0.0112**

This is an important limitation.

It indicates that the measured linguistic feature changes do not provide a complete predictive explanation of detector probability.

---

## Q7. What is the main contribution?

The main contribution is the experimental framework and evidence showing:

```text
controlled humanization
        ↓
systematic linguistic change
        ↓
progressive detector degradation
        ↓
reproducible across seeds
```

---

## Q8. Is the interactive detector itself the research contribution?

No.

The interactive detector is an application layer built from the research models.

The core contribution is the controlled humanization and detector-degradation study.

---

# 39. Future Research

The current implementation is complete.

Future research can extend it by:

### 39.1 More Detector Architectures

Add:

* neural text classifiers,
* transformer-based classifiers,
* additional linguistic detectors,
* external detector systems.

### 39.2 Real Human Editing

Compare algorithmic humanization with text edited by actual human participants.

### 39.3 More AI Generation Models

Evaluate text generated by multiple AI systems rather than a single source distribution.

### 39.4 More Domains

Test:

* academic writing,
* news,
* essays,
* technical writing,
* creative writing,
* social media.

### 39.5 Finer Humanization Levels

Use more modification levels to obtain a more continuous detector degradation curve.

### 39.6 Causal Feature Experiments

Individually manipulate linguistic properties to determine whether specific changes have causal effects on detector behavior.

### 39.7 Multilingual Experiments

Repeat the methodology across different languages.

### 39.8 Cross-Domain Generalization

Train detectors on one domain and evaluate degradation on another.

---

# 40. Final Research Contribution Statement

The project's strongest contribution can be stated as follows:

> **This study introduces a controlled experimental framework for measuring AI-text detector degradation under progressive humanization and demonstrates that detector performance decreases systematically as AI-generated text undergoes increasing modification. The degradation is detector-family dependent, reproducible across multiple training seeds, and associated with systematic changes in lexical and syntactic properties.**

The study therefore shifts the framing of AI-text detection from:

```text
AI vs Human
```

toward:

```text
AI
 ↓
progressive modification
 ↓
changing linguistic characteristics
 ↓
changing detector evidence
 ↓
detector degradation
```

This continuum-based framing is the central conceptual contribution of the project.

---

# 41. Final Conclusion

The completed experimental pipeline demonstrates that AI-text detection should not be viewed only as a static AI-versus-human classification problem.

When AI-generated text is progressively modified, detector performance changes substantially.

The effect is:

* progressive,
* measurable,
* reproducible across seeds,
* detector-family dependent,
* associated with systematic linguistic changes,
* and sensitive to the operational definition of detector collapse.

The primary experiment found that:

* TF-IDF Logistic Regression fell below 50% detection at approximately **29.81% measured modification**.
* TF-IDF Linear SVM fell below 50% detection at approximately **29.81% measured modification**.
* The linguistic detector fell below 50% detection at approximately **39.35% measured modification**.

The multi-seed analysis confirmed that the degradation pattern is robust.

The feature analysis demonstrated systematic trajectories in lexical and syntactic properties.

The multivariate analysis showed that detector degradation is not adequately explained by a single linguistic feature.

The sensitivity analysis demonstrated that the exact numerical collapse point depends on the operational threshold, reinforcing the need to avoid claiming a universal detector failure percentage.

The Phase 9 application successfully converted the trained research models into a reusable interactive prototype.

The Phase 10 audit confirmed that the research implementation, outputs, models, documentation, and application components are present.

Therefore, the strongest final conclusion is:

> **AI-text detector performance progressively degrades under controlled humanization, and this degradation is associated with reproducible changes in the lexical and syntactic properties of the text.**

The project does not claim that all AI detectors fail at one universal humanization percentage.

Instead, it provides experimental evidence for a broader and more defensible research conclusion:

> **AI-text detection is not static under progressive text transformation. Detector reliability depends on the degree and nature of modification applied to the generated text.**

---

# Project Completion Status

```text
╔══════════════════════════════════════════════╗
║       AI TEXT DETECTOR RESEARCH              ║
║                                              ║
║  Experimental Pipeline      COMPLETE   ✓     ║
║  Detector Analysis          COMPLETE   ✓     ║
║  Humanization Experiment    COMPLETE   ✓     ║
║  Feature Analysis           COMPLETE   ✓     ║
║  Robustness Validation      COMPLETE   ✓     ║
║  Interactive Application    COMPLETE   ✓     ║
║  Final Project Audit        COMPLETE   ✓     ║
║                                              ║
║  PROJECT STATUS: COMPLETE                    ║
╚══════════════════════════════════════════════╝
```

**Final project evidence includes:**

* 45 Python source scripts
* 79 CSV research/result files
* 29 research figures
* 6 reusable trained models
* complete experimental logs
* complete research documentation
* interactive detector application
* application validation
* final reproducibility audit

---
