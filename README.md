# AI Text Detector Research

### Controlled Humanization, Detector Disagreement, Linguistic Feature Analysis, and Robustness Validation

> **Research project status: COMPLETE through Phase 8**

---

## 📌 Project Overview

This project investigates how AI-generated text detectors behave when AI-generated text is progressively modified to become more human-like.

Rather than treating AI-text detection as a simple binary problem:

```text
AI text  vs  Human text
````

this research studies detection performance across a controlled continuum:

```text
Original AI Text
      │
      ▼
  10% Humanization
      │
      ▼
  20% Humanization
      │
      ▼
  30% Humanization
      │
      ▼
  40% Humanization
      │
      ▼
  ~44% Actual Humanization
      │
      ▼
Detector Performance Degradation
```

The central research question is:

> **How does progressive humanization of AI-generated text affect different AI-text detectors, and what linguistic changes are associated with detector degradation?**

---

# 🎯 Research Objectives

The project was designed around five major objectives:

1. **Build multiple AI-text detector families.**
2. **Measure disagreement between detector families.**
3. **Study detector performance under controlled humanization.**
4. **Identify linguistic features associated with detector degradation.**
5. **Validate the findings using multiple random seeds and sensitivity analysis.**

---

# 🔬 Experimental Pipeline

The complete research pipeline is:

```text
┌─────────────────────────────┐
│      Dataset Preparation    │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   Linguistic Feature        │
│       Extraction            │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│     Baseline Detectors      │
│  LR + SVM + Linguistic LR   │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    Detector Disagreement    │
│         Analysis            │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Controlled Humanization     │
│       Experiment            │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   Detector Degradation      │
│        Analysis             │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Individual Feature          │
│       Trajectories          │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│ Feature ↔ Detector          │
│       Relationships         │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    Multivariate Analysis    │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│     Cross-Detector          │
│        Analysis             │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    Research Contribution    │
│         Ranking             │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   Multi-Seed Robustness     │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  Sensitivity Analysis       │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│     Final Validation        │
└─────────────────────────────┘
```

---

# 📊 Dataset

The main controlled dataset contains:

| Component    |   Size |
| ------------ | -----: |
| Total texts  | 40,000 |
| AI texts     | 20,000 |
| Human texts  | 20,000 |
| Training set | 32,000 |
| Testing set  |  8,000 |

The primary detector split uses:

```text
test_size = 0.20
random_state = 42
stratify = source
```

---

# 🤖 Detector Families

Three detector families are evaluated.

## 1. TF-IDF Logistic Regression

Text is represented using TF-IDF features with:

```text
Maximum features: 100,000
N-grams: unigrams + bigrams
Sublinear TF: enabled
Classifier: Logistic Regression
```

---

## 2. TF-IDF Linear SVM

The same TF-IDF representation is used with:

```text
Classifier: Linear SVM
```

This provides a second lexical/statistical detector with a different decision model.

---

## 3. Linguistic Feature Detector

The third detector uses 30 manually defined linguistic features followed by standardization and Logistic Regression.

The features cover:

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

### Part-of-Speech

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

### Dependency / grammatical

```text
root_ratio
subject_ratio
object_ratio
modifier_ratio
prepositional_modifier_ratio
avg_dependency_depth
max_dependency_depth
```

---

# 🧪 Controlled Humanization Experiment

The central experiment uses:

```text
1,000 original AI texts
6 requested humanization levels
6,000 total humanization rows
```

Requested levels:

```text
0%
10%
20%
30%
40%
50%
```

Because the modification procedure operates on editable words, the final requested 50% level produced approximately 43.70% actual modification.

### Actual measured modification

| Requested | Actual modification |
| --------: | ------------------: |
|       0.0 |               0.00% |
|       0.1 |               9.85% |
|       0.2 |              19.85% |
|       0.3 |              29.81% |
|       0.4 |              39.35% |
|       0.5 |              43.70% |

---

# 📉 Main Result — Detector Degradation

The central experimental result is a progressive decline in AI detection as humanization increases.

| Actual modification | Linguistic | TF-IDF LR | TF-IDF SVM |
| ------------------: | ---------: | --------: | ---------: |
|               0.00% |      64.0% |     94.9% |      98.9% |
|               9.85% |      58.8% |     89.2% |      95.3% |
|              19.85% |      52.8% |     74.5% |      74.3% |
|              29.81% |      50.1% |     48.2% |      40.2% |
|              39.35% |      46.5% |     22.1% |      18.3% |
|              43.70% |      46.1% |     13.7% |       9.9% |

The overall pattern is:

```text
Humanization ↑
      │
      ▼
AI detection ↓
```

---

# ⚠️ Detection Collapse

For the primary experiment, detector "collapse" is defined as:

> **The first measured humanization level at which AI detection falls below 50%.**

This is a measured experimental point, not a claim of a universal threshold.

### Primary collapse points

| Detector                   | First sub-50% level |
| -------------------------- | ------------------: |
| TF-IDF Logistic Regression |              29.81% |
| TF-IDF Linear SVM          |              29.81% |
| Linguistic detector        |              39.35% |

Therefore, under this experimental setup:

> The TF-IDF detectors enter the sub-50% detection region at approximately 30% measured modification, while the linguistic detector crosses below 50% at approximately 40%.

---

# 🧬 Linguistic Feature Changes

Progressive humanization produces systematic changes in several linguistic variables.

The strongest feature/edit-level relationships include:

| Feature              | Spearman ρ |
| -------------------- | ---------: |
| stopword_ratio       |     -0.640 |
| noun_ratio           |     +0.541 |
| modifier_ratio       |     +0.445 |
| repetition_ratio     |     -0.404 |
| type_token_ratio     |     +0.404 |
| auxiliary_ratio      |     -0.402 |
| verb_ratio           |     -0.401 |
| proper_noun_ratio    |     +0.384 |
| object_ratio         |     +0.286 |
| preposition_ratio    |     -0.274 |
| word_length_std      |     +0.260 |
| avg_dependency_depth |     -0.246 |

These results suggest that humanization is associated with changes across multiple lexical and syntactic dimensions.

---

# 🔎 Detector Disagreement

An important part of the research examines cases where detector families disagree.

The Phase 5 analysis found substantial detector disagreement.

The analysis included:

```text
AI all-correct cases
Human all-correct cases
AI disagreement cases
Human disagreement cases
AI detection failures
Human detection failures
```

The feature analysis indicates that disagreement is associated with measurable differences in linguistic characteristics.

This supports an important methodological point:

> **A single detector should not automatically be treated as representative of all AI-text detectors.**

Different detector families may respond to different textual evidence.

---

# 📐 Within-Level Analysis

A major methodological step in Phase 7 was to examine feature/detector relationships **within each humanization level**.

This helps reduce a major confounding problem:

```text
Humanization level ↑
       │
       ├── Feature changes
       │
       └── Detector probability changes
```

A simple aggregate correlation could therefore produce a misleading relationship.

Within-level analysis instead asks:

> Among texts at approximately the same humanization level, are feature differences still associated with detector probability?

This provides stronger evidence than relying only on aggregate level correlations.

---

# 🧮 Multivariate Analysis

A multivariate model was used to predict linguistic detector probability from feature changes and humanization level.

Results:

```text
Training R² : 0.0602
Training MAE: 0.2170
CV R²       : 0.0112
```

The low cross-validation R² is scientifically important.

It means the study does **not** support the claim that detector behaviour can be explained by a small number of individual linguistic features.

Instead, the evidence is more consistent with:

> **Detector degradation being associated with a distributed collection of linguistic changes.**

---

# 🏆 Research Feature Candidates

The Phase 7 synthesis ranked features using multiple evidence sources.

Top candidates included:

```text
1.  stopword_ratio
2.  word_length_std
3.  noun_ratio
4.  auxiliary_ratio
5.  avg_word_length
6.  object_ratio
7.  proper_noun_ratio
8.  avg_dependency_depth
9.  preposition_ratio
10. type_token_ratio
```

These are **research candidates**, not claims of causal features.

---

# 🔁 Robustness Validation — Phase 8

The primary TF-IDF humanization experiment was repeated across five random seeds:

```text
13
21
42
77
123
```

The progressive degradation pattern remained stable.

## Logistic Regression

| Modification | Mean detection |    SD |
| -----------: | -------------: | ----: |
|        0.00% |         94.66% | 0.57% |
|        9.85% |         88.80% | 0.50% |
|       19.85% |         74.98% | 0.81% |
|       29.81% |         48.92% | 0.92% |
|       39.35% |         22.76% | 0.67% |
|       43.70% |         13.96% | 0.84% |

## SVM

| Modification | Mean detection |    SD |
| -----------: | -------------: | ----: |
|        0.00% |         98.06% | 0.57% |
|        9.85% |         94.38% | 0.55% |
|       19.85% |         73.82% | 1.52% |
|       29.81% |         40.00% | 1.97% |
|       39.35% |         18.28% | 1.15% |
|       43.70% |         10.24% | 0.91% |

---

# 📊 Collapse Stability

Across five seeds:

### Logistic Regression

```text
Mean collapse:       31.72%
Median collapse:     29.81%
Standard deviation:   4.27%
Modal level:         29.81%
Modal proportion:    80%
```

### Linear SVM

```text
Mean collapse:       29.81%
Median collapse:     29.81%
Standard deviation:   0.00%
Modal level:         29.81%
Modal proportion:   100%
```

This provides strong evidence that the main degradation pattern is not dependent on a single random train/test split.

---

# 🧪 Sensitivity Analysis

Alternative detection thresholds were evaluated:

```text
0.60
0.55
0.50
0.45
0.40
```

The precise measured collapse point changes depending on the threshold.

However, the overall degradation pattern remains.

This leads to an important scientific qualification:

> **The project does not claim a universal humanization percentage at which AI detectors fail.**

Instead, the defensible claim is that:

> **Controlled humanization produces reproducible detector degradation, with TF-IDF detectors entering the sub-50% detection region at approximately 30% measured modification under the primary experimental configuration.**

---

# 🧠 Main Research Findings

## Finding 1 — Detector disagreement is substantial

Different detector families do not behave identically on the same texts.

---

## Finding 2 — Humanization progressively reduces detection

All evaluated detector families show declining AI detection as humanization increases.

---

## Finding 3 — TF-IDF detectors degrade particularly strongly

Both TF-IDF detectors cross below 50% detection at approximately 29.81% measured modification.

---

## Finding 4 — The linguistic detector degrades more gradually

The linguistic detector crosses below 50% at approximately 39.35% measured modification.

---

## Finding 5 — Humanization affects multiple linguistic dimensions

The strongest changes involve:

```text
stopword usage
lexical diversity
repetition
noun usage
verb/auxiliary usage
syntactic depth
word-length variation
```

---

## Finding 6 — No single feature explains detector failure

The low multivariate cross-validation R² argues against a simple single-feature explanation.

---

## Finding 7 — The degradation pattern is robust

The same overall trend remains across five training seeds.

---

## Finding 8 — Exact collapse thresholds are not universal

Sensitivity analysis demonstrates that the numerical collapse point depends on the operational threshold.

The research therefore emphasizes the **degradation pattern**, rather than claiming one universal number.

---

# 📁 Repository Structure

```text
AI_TEXT_DETECTOR_RESEARCH/
│
├── README.md
│
├── AI_TEXT_DETECTOR_RESEARCH_REPORT.md
│
├── research_experiment_log.md
│
├── data/
│   ├── length_controlled_sample.csv
│   └── humanization_dataset.csv
│
├── src/
│   ├── dataset preparation scripts
│   ├── feature extraction scripts
│   ├── detector training scripts
│   ├── disagreement analysis scripts
│   ├── humanization scripts
│   ├── Phase 7 analysis scripts
│   └── Phase 8 validation scripts
│
├── results/
│   ├── CSV experimental results
│   ├── statistical summaries
│   ├── detector predictions
│   └── research figures
│
└── .venv/
```

---

# 📚 Documentation

This project intentionally maintains three levels of documentation.

### `README.md`

This file.

Purpose:

```text
Quick project overview
Research question
Methodology
Main results
Repository structure
```

---

### `AI_TEXT_DETECTOR_RESEARCH_REPORT.md`

The complete research report.

It contains:

```text
Abstract
Introduction
Methodology
Dataset
Detector architecture
Phase 5 findings
Phase 6 findings
Phase 7 analysis
Phase 8 robustness
Research contribution
Limitations
Threats to validity
Final conclusions
```

---

### `research_experiment_log.md`

The detailed implementation record.

It contains:

```text
Experiment sequence
Scripts executed
Commands
Dataset sizes
Outputs
Intermediate results
Errors encountered
Fixes
Generated files
Reproducibility information
Final validation
```

---

# ▶️ Reproducing the Experiments

The project was developed using Python.

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

Then execute the project scripts in their experimental order.

The recommended full execution sequence is documented in:

```text
research_experiment_log.md
```

The experiment log should be treated as the authoritative implementation/reproducibility record.

---

# 📈 Important Result Files

## Humanization results

```text
results/humanization_detector_results.csv
results/humanization_detector_individual_predictions.csv
results/humanization_linguistic_detector_results.csv
results/combined_humanization_results.csv
results/humanization_collapse_summary.csv
```

## Phase 7

```text
results/phase7_individual_feature_changes.csv
results/phase7_feature_detector_relationships.csv
results/phase7_multivariate_coefficients.csv
results/phase7_multivariate_permutation_importance.csv
results/phase7_cross_detector_dataset.csv
results/phase7_research_contribution_ranking.csv
```

## Phase 8

```text
results/phase8_multiseed_summary.csv
results/phase8_collapse_stability_summary.csv
results/phase8_threshold_sensitivity.csv
results/phase8_direction_stability.csv
results/phase8_sensitivity_summary.csv
results/phase8_final_validation_summary.csv
```

---

# 🖼️ Research Figures

Important final figures include:

```text
results/phase7_figure1_detector_collapse.png
results/phase7_figure2_feature_detector_heatmap.png
results/phase7_figure3_feature_evidence_ranking.png
results/phase7_figure5_mean_detector_collapse.png
results/phase7_figure6_detector_disagreement_range.png
```

Earlier humanization figures include:

```text
results/humanization_detector_curves.png
results/mean_humanization_detection_curve.png
results/humanization_detector_disagreement.png
results/detector_survival_curve.png
```

---

# ⚠️ Scientific Limitations

The findings should be interpreted within the experimental setup.

The project does **not** establish:

* a universal humanization threshold,
* a universal detector failure point,
* causality for individual linguistic features,
* that the tested detectors represent all AI detectors,
* or that algorithmic humanization perfectly represents human editing.

The results are specific to:

```text
Dataset
Detector architectures
Humanization procedure
Feature extraction pipeline
Experimental thresholds
```

---

# 🔬 Future Research

The current implementation is complete, but the research can be extended by:

* Testing additional detector architectures.
* Testing external/commercial detector systems.
* Using text edited by real human participants.
* Testing multiple AI generation models.
* Testing multiple writing domains and genres.
* Increasing the number of humanization levels.
* Testing multilingual datasets.
* Studying cross-domain generalization.
* Performing controlled intervention experiments on individual features.
* Increasing the size and diversity of the humanization dataset.

---

# 🧑‍🏫 One-Minute Explanation for a Research Guide

> **This project investigates how AI-text detectors behave when AI-generated text is progressively humanized. We first built three detector families: TF-IDF Logistic Regression, TF-IDF SVM, and a linguistic-feature-based detector. We then studied disagreement between the detectors and identified linguistic differences associated with those disagreements.**
>
> **Next, we created a controlled humanization dataset using 1,000 AI texts at progressively increasing modification levels. As humanization increased, all detectors showed declining AI detection. The TF-IDF Logistic Regression and SVM detectors crossed below 50% detection at approximately 30% measured modification, while the linguistic detector crossed below 50% at approximately 39%.**
>
> **We then examined individual linguistic feature trajectories and their relationships with detector probabilities. Features such as stopword ratio, noun ratio, repetition ratio, lexical diversity, auxiliary usage, and word-length variation showed systematic changes. A multivariate model showed that no small set of features fully explains detector behaviour.**
>
> **Finally, we repeated the detector experiments across five random seeds and performed threshold sensitivity analysis. The overall degradation pattern remained stable. Therefore, the main contribution is not a claim of one universal detector-failure threshold, but evidence that controlled humanization produces reproducible detector degradation associated with systematic linguistic changes.**

---

# 🏁 Project Status

| Phase                                   | Status     |
| --------------------------------------- | ---------- |
| Phase 1 — Dataset Preparation           | ✅ Complete |
| Phase 2 — Feature Extraction            | ✅ Complete |
| Phase 3 — Baseline Detectors            | ✅ Complete |
| Phase 4 — Detector Disagreement         | ✅ Complete |
| Phase 5 — Disagreement Feature Analysis | ✅ Complete |
| Phase 6 — Controlled Humanization       | ✅ Complete |
| Phase 7 — Mechanism / Feature Analysis  | ✅ Complete |
| Phase 8 — Robustness & Validation       | ✅ Complete |

---

# 🏆 Final Research Statement

> **Under the controlled experimental conditions of this study, progressive humanization of AI-generated text produces a reproducible decline in AI-text detector performance. The degradation differs across detector families and is associated with systematic changes in lexical and syntactic features. Multi-seed and sensitivity analyses support the robustness of the overall degradation pattern while indicating that any exact numerical collapse threshold is dependent on the operational definition and experimental setup.**

---

## 📌 Documentation Map

```text
                    ┌─────────────────────┐
                    │      README.md      │
                    │                     │
                    │ "What is this       │
                    │  project?"          │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
┌────────────────────────────┐  ┌────────────────────────────┐
│ AI_TEXT_DETECTOR_          │  │ research_experiment_log.md │
│ RESEARCH_REPORT.md         │  │                            │
│                            │  │ "Exactly what did we run?" │
│ "What did we discover?"   │  │                            │
└────────────────────────────┘  └────────────────────────────┘
```

### In short:

```text
README.md
    ↓
Quick understanding

RESEARCH_REPORT.md
    ↓
Research explanation

research_experiment_log.md
    ↓
Implementation + reproducibility record
