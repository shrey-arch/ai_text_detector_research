import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

HUMANIZATION_FILE = (
    DATA_DIR / "humanization_dataset.csv"
)

TRAIN_FILE = (
    DATA_DIR / "length_controlled_sample.csv"
)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("Loading training dataset...")

base = pd.read_csv(
    TRAIN_FILE
)

print(
    "Training dataset:",
    len(base)
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    base,
    test_size=0.20,
    random_state=42,
    stratify=base["source"]
)

print(
    "Training rows:",
    len(train_df)
)

print(
    "Testing rows:",
    len(test_df)
)


# ============================================================
# TF-IDF
# ============================================================

print("\nBuilding TF-IDF model...")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(
    train_df["text"]
)

y_train = (
    train_df["source"]
    .map({
        "human": 0,
        "ai": 1
    })
    .values
)


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

print("Training Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_model.fit(
    X_train,
    y_train
)


# ============================================================
# LINEAR SVM
# ============================================================

print("Training Linear SVM...")

svm_model = LinearSVC(
    random_state=42
)

svm_model.fit(
    X_train,
    y_train
)


# ============================================================
# LINGUISTIC DETECTOR
# ============================================================

print("\nPreparing linguistic detector...")

lexical = pd.read_csv(
    RESULTS_DIR /
    "lexical_features.csv"
)

syntactic = pd.read_csv(
    RESULTS_DIR /
    "syntactic_features.csv"
)


linguistic_features = [
    "type_token_ratio",
    "avg_word_length",
    "word_length_std",
    "repetition_ratio",
    "stopword_ratio",
    "punctuation_density",
    "comma_density",
    "question_density",
    "exclamation_density",
    "digit_density",
    "uppercase_density",

    "noun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "pronoun_ratio",
    "determiner_ratio",
    "preposition_ratio",
    "conjunction_ratio",
    "subordinator_ratio",
    "auxiliary_ratio",
    "proper_noun_ratio",
    "number_ratio",
    "root_ratio",
    "subject_ratio",
    "object_ratio",
    "modifier_ratio",
    "prepositional_modifier_ratio",
    "avg_dependency_depth",
    "max_dependency_depth"
]


ling_features = pd.concat(
    [
        lexical,
        syntactic
    ],
    axis=1
)


ling_features = (
    ling_features.loc[
        :,
        ~ling_features.columns.duplicated()
    ]
)


X_ling = ling_features[
    linguistic_features
]

y_ling = (
    base["source"]
    .map({
        "human": 0,
        "ai": 1
    })
    .values
)


# Same reproducible split

train_idx, test_idx = train_test_split(
    np.arange(len(base)),
    test_size=0.20,
    random_state=42,
    stratify=base["source"]
)


scaler = StandardScaler()

X_ling_train = scaler.fit_transform(
    X_ling.iloc[train_idx]
)

X_ling_test = scaler.transform(
    X_ling.iloc[test_idx]
)


ling_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

ling_model.fit(
    X_ling_train,
    y_ling[train_idx]
)


print("All detectors trained.")


# ============================================================
# LOAD HUMANIZATION DATA
# ============================================================

print("\nLoading humanization dataset...")

humanization = pd.read_csv(
    HUMANIZATION_FILE
)

print(
    "Humanized rows:",
    len(humanization)
)


# ============================================================
# DETECTOR EVALUATION
# ============================================================

aggregate_results = []

individual_results = []

levels = sorted(
    humanization[
        "humanization_level"
    ].unique()
)


for level in levels:

    subset = humanization[
        humanization[
            "humanization_level"
        ] == level
    ].copy()

    print(
        f"\nProcessing level: "
        f"{level:.2f}"
    )

    texts = (
        subset[
            "modified_text"
        ]
        .fillna("")
        .tolist()
    )


    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    X_text = vectorizer.transform(
        texts
    )


    # Logistic Regression

    lr_predictions = (
        lr_model
        .predict(X_text)
    )

    lr_probabilities = (
        lr_model
        .predict_proba(X_text)[:, 1]
    )


    # Linear SVM

    svm_predictions = (
        svm_model
        .predict(X_text)
    )

    svm_scores = (
        svm_model
        .decision_function(X_text)
    )


    # Convert SVM decision score to
    # a sigmoid-based 0-1 score.
    svm_probabilities = (
        1.0 /
        (
            1.0 +
            np.exp(
                -np.clip(
                    svm_scores,
                    -50,
                    50
                )
            )
        )
    )


    # --------------------------------------------------------
    # LINGUISTIC DETECTOR
    # --------------------------------------------------------
    #
    # IMPORTANT:
    #
    # We do not calculate spaCy features here.
    # Those were already calculated by
    # humanization_linguistic_features.py.
    #
    # We will merge the linguistic predictions
    # from the existing Phase 7 individual file
    # if available.
    #
    # --------------------------------------------------------


    # --------------------------------------------------------
    # Actual labels
    # --------------------------------------------------------

    actual = np.ones(
        len(subset),
        dtype=int
    )


    # --------------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------------

    lr_detection = (
        lr_predictions == 1
    ).mean()

    svm_detection = (
        svm_predictions == 1
    ).mean()


    aggregate_results.append({

        "requested_level":
            level,

        "actual_edit_percentage":
            subset[
                "actual_edit_percentage"
            ].mean(),

        "texts":
            len(subset),

        "lr_accuracy":
            lr_detection,

        "lr_ai_detection_rate":
            lr_detection,

        "svm_accuracy":
            svm_detection,

        "svm_ai_detection_rate":
            svm_detection
    })


    # --------------------------------------------------------
    # Individual predictions
    # --------------------------------------------------------

    for i, (_, row) in enumerate(
        subset.iterrows()
    ):

        individual_results.append({

            "original_id":
                row["original_id"],

            "humanization_level":
                row["humanization_level"],

            "actual_edit_percentage":
                row["actual_edit_percentage"],

            "lr_prediction":
                int(
                    lr_predictions[i]
                ),

            "lr_ai_probability":
                float(
                    lr_probabilities[i]
                ),

            "svm_prediction":
                int(
                    svm_predictions[i]
                ),

            "svm_ai_probability":
                float(
                    svm_probabilities[i]
                )
        })


# ============================================================
# AGGREGATE RESULTS
# ============================================================

results_df = pd.DataFrame(
    aggregate_results
)


print(
    "\n========================================"
)

print(
    "HUMANIZATION DETECTION RESULTS"
)

print(
    "========================================"
)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE AGGREGATE RESULTS
# ============================================================

aggregate_file = (
    RESULTS_DIR /
    "humanization_detector_results.csv"
)

results_df.to_csv(
    aggregate_file,
    index=False
)


# ============================================================
# SAVE INDIVIDUAL RESULTS
# ============================================================

individual_df = pd.DataFrame(
    individual_results
)

individual_file = (
    RESULTS_DIR /
    "humanization_detector_individual_predictions.csv"
)

individual_df.to_csv(
    individual_file,
    index=False
)


print(
    "\n========================================"
)

print(
    "INDIVIDUAL DETECTOR PREDICTIONS SAVED"
)

print(
    "========================================"
)

print(
    "Rows:",
    len(individual_df)
)

print(
    "Saved:",
    aggregate_file
)

print(
    "Saved:",
    individual_file
)

print(
    "\nColumns:"
)

print(
    individual_df.columns.tolist()
)

print(
    "\nPhase 6 detector prediction update complete."
)