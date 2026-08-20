import re
import pandas as pd
import numpy as np
import spacy

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

SEED = 42

DATA_PATH = Path("data/length_controlled_sample.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

print("Loading spaCy model...")

nlp = spacy.load(
    "en_core_web_sm",
    disable=["ner"]
)

print("spaCy loaded.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_syntactic_features(text):

    doc = nlp(str(text))

    tokens = [
        token for token in doc
        if not token.is_space
    ]

    if not tokens:
        return {}

    token_count = len(tokens)

    # --------------------------------------------------------
    # POS categories
    # --------------------------------------------------------

    pos_counts = {}

    for token in tokens:

        pos = token.pos_

        pos_counts[pos] = (
            pos_counts.get(pos, 0) + 1
        )

    def pos_ratio(pos):
        return (
            pos_counts.get(pos, 0)
            / token_count
        )

    # --------------------------------------------------------
    # Sentence statistics
    # --------------------------------------------------------

    sentences = list(doc.sents)

    sentence_lengths = [
        len([
            token for token in sentence
            if not token.is_space
        ])
        for sentence in sentences
    ]

    if sentence_lengths:

        avg_sentence_length = np.mean(
            sentence_lengths
        )

        sentence_length_std = np.std(
            sentence_lengths
        )

        sentence_length_max = np.max(
            sentence_lengths
        )

        sentence_length_min = np.min(
            sentence_lengths
        )

    else:

        avg_sentence_length = 0
        sentence_length_std = 0
        sentence_length_max = 0
        sentence_length_min = 0

    # --------------------------------------------------------
    # Dependency characteristics
    # --------------------------------------------------------

    dependency_counts = {}

    for token in tokens:

        dep = token.dep_

        dependency_counts[dep] = (
            dependency_counts.get(dep, 0) + 1
        )

    def dep_ratio(dep):
        return (
            dependency_counts.get(dep, 0)
            / token_count
        )

    # --------------------------------------------------------
    # Tree depth approximation
    # --------------------------------------------------------

    depths = []

    for token in tokens:

        depth = 0
        current = token

        while current.head != current:

            depth += 1
            current = current.head

            if depth > 50:
                break

        depths.append(depth)

    avg_dependency_depth = (
        np.mean(depths)
        if depths
        else 0
    )

    max_dependency_depth = (
        np.max(depths)
        if depths
        else 0
    )

    # --------------------------------------------------------
    # Feature dictionary
    # --------------------------------------------------------

    return {

        # POS ratios
        "noun_ratio": pos_ratio("NOUN"),
        "verb_ratio": pos_ratio("VERB"),
        "adjective_ratio": pos_ratio("ADJ"),
        "adverb_ratio": pos_ratio("ADV"),
        "pronoun_ratio": pos_ratio("PRON"),
        "determiner_ratio": pos_ratio("DET"),
        "preposition_ratio": pos_ratio("ADP"),
        "conjunction_ratio": pos_ratio("CCONJ"),
        "subordinator_ratio": pos_ratio("SCONJ"),
        "auxiliary_ratio": pos_ratio("AUX"),
        "proper_noun_ratio": pos_ratio("PROPN"),
        "number_ratio": pos_ratio("NUM"),

        # Sentence structure
        "sentence_count": len(sentences),
        "avg_sentence_length": avg_sentence_length,
        "sentence_length_std": sentence_length_std,
        "sentence_length_min": sentence_length_min,
        "sentence_length_max": sentence_length_max,

        # Dependency structure
        "root_ratio": dep_ratio("ROOT"),
        "subject_ratio": (
            dep_ratio("nsubj")
            + dep_ratio("nsubjpass")
        ),
        "object_ratio": (
            dep_ratio("dobj")
            + dep_ratio("obj")
        ),
        "modifier_ratio": (
            dep_ratio("amod")
            + dep_ratio("advmod")
        ),
        "prepositional_modifier_ratio": dep_ratio("prep"),

        # Syntactic depth
        "avg_dependency_depth":
            avg_dependency_depth,

        "max_dependency_depth":
            max_dependency_depth
    }


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Rows:", len(df))

print("\nClass distribution:")
print(df["source"].value_counts())


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting syntactic features...")

feature_rows = []

for i, text in enumerate(df["text"]):

    feature_rows.append(
        extract_syntactic_features(text)
    )

    if (i + 1) % 1000 == 0:

        print(
            f"Processed {i + 1}/{len(df)}"
        )


features_df = pd.DataFrame(
    feature_rows
)

features_df["label"] = df["label"].values


print("\nFeature matrix shape:")
print(features_df.shape)

print("\nFeature names:")
print(
    [
        col
        for col in features_df.columns
        if col != "label"
    ]
)


# ============================================================
# FEATURE STATISTICS
# ============================================================

feature_columns = [
    col
    for col in features_df.columns
    if col != "label"
]

statistics = []

for feature in feature_columns:

    human = features_df.loc[
        features_df["label"] == 0,
        feature
    ]

    ai = features_df.loc[
        features_df["label"] == 1,
        feature
    ]

    statistics.append({

        "feature": feature,

        "human_mean":
            human.mean(),

        "ai_mean":
            ai.mean(),

        "human_median":
            human.median(),

        "ai_median":
            ai.median(),

        "difference":
            ai.mean() - human.mean()
    })


statistics_df = pd.DataFrame(
    statistics
)

print("\n========================================")
print("SYNTACTIC FEATURE STATISTICS")
print("========================================")

print(
    statistics_df.to_string(
        index=False
    )
)


# ============================================================
# TRAIN / TEST
# ============================================================

X = features_df[
    feature_columns
]

y = features_df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)


# ============================================================
# MODEL
# ============================================================

model = Pipeline([

    (
        "imputer",
        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=SEED
        )
    )
])


print("\nTraining syntactic classifier...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(
    X_test
)

probabilities = (
    model.predict_proba(
        X_test
    )[:, 1]
)


accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

auc = roc_auc_score(
    y_test,
    probabilities
)


print("\n========================================")
print("SYNTACTIC MODEL RESULTS")
print("========================================")

print(
    "Accuracy :",
    round(accuracy, 4)
)

print(
    "Precision:",
    round(precision, 4)
)

print(
    "Recall   :",
    round(recall, 4)
)

print(
    "F1       :",
    round(f1, 4)
)

print(
    "ROC-AUC  :",
    round(auc, 4)
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Human",
            "AI"
        ]
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

classifier = model.named_steps[
    "classifier"
]

coefficients = classifier.coef_[0]

importance_df = pd.DataFrame({

    "feature":
        feature_columns,

    "coefficient":
        coefficients,

    "absolute_coefficient":
        np.abs(coefficients)
})

importance_df = importance_df.sort_values(
    "absolute_coefficient",
    ascending=False
)


print("\n========================================")
print("SYNTACTIC FEATURE IMPORTANCE")
print("========================================")

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

features_df.to_csv(
    RESULTS_DIR /
    "syntactic_features.csv",
    index=False
)

statistics_df.to_csv(
    RESULTS_DIR /
    "syntactic_feature_statistics.csv",
    index=False
)

importance_df.to_csv(
    RESULTS_DIR /
    "syntactic_feature_importance.csv",
    index=False
)

pd.DataFrame([{

    "dataset":
        "length_controlled",

    "model":
        "logistic_regression_syntactic",

    "accuracy":
        accuracy,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "roc_auc":
        auc

}]).to_csv(
    RESULTS_DIR /
    "syntactic_model_results.csv",
    index=False
)


print("\nResults saved to results/")