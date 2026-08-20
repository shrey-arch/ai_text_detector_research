import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as LR
import joblib


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

MODELS_DIR.mkdir(exist_ok=True)


TRAIN_FILE = DATA_DIR / "length_controlled_sample.csv"


# ============================================================
# FEATURES
# ============================================================

LINGUISTIC_FEATURES = [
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
    "max_dependency_depth",
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 50)
print("PHASE 9 — TRAINING REUSABLE DETECTOR MODELS")
print("=" * 50)

print("\nLoading training dataset...")

base = pd.read_csv(TRAIN_FILE)

print("Rows:", len(base))


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    base,
    test_size=0.20,
    random_state=42,
    stratify=base["source"],
)

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))


# ============================================================
# TF-IDF
# ============================================================

print("\nBuilding TF-IDF model...")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    sublinear_tf=True,
)

X_train = vectorizer.fit_transform(train_df["text"])

y_train = (
    train_df["source"]
    .map({
        "human": 0,
        "ai": 1,
    })
    .values
)


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

print("Training Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
)

lr_model.fit(
    X_train,
    y_train,
)


# ============================================================
# LINEAR SVM
# ============================================================

print("Training Linear SVM...")

svm_model = LinearSVC(
    random_state=42,
)

svm_model.fit(
    X_train,
    y_train,
)


# ============================================================
# LINGUISTIC FEATURES
# ============================================================

print("\nLoading linguistic features...")

lexical_file = RESULTS_DIR / "lexical_features.csv"
syntactic_file = RESULTS_DIR / "syntactic_features.csv"

lexical = pd.read_csv(lexical_file)
syntactic = pd.read_csv(syntactic_file)

ling_features = pd.concat(
    [
        lexical,
        syntactic,
    ],
    axis=1,
)

ling_features = ling_features.loc[
    :,
    ~ling_features.columns.duplicated(),
]

X_ling = ling_features[
    LINGUISTIC_FEATURES
]

y_ling = (
    base["source"]
    .map({
        "human": 0,
        "ai": 1,
    })
    .values
)


# ============================================================
# SAME SPLIT
# ============================================================

train_idx, test_idx = train_test_split(
    np.arange(len(base)),
    test_size=0.20,
    random_state=42,
    stratify=base["source"],
)


# ============================================================
# STANDARDIZATION
# ============================================================

print("Training linguistic detector...")

scaler = StandardScaler()

X_ling_train = scaler.fit_transform(
    X_ling.iloc[train_idx]
)


# ============================================================
# LINGUISTIC LOGISTIC REGRESSION
# ============================================================

ling_model = LR(
    max_iter=1000,
    random_state=42,
)

ling_model.fit(
    X_ling_train,
    y_ling[train_idx],
)


# ============================================================
# SAVE MODELS
# ============================================================

print("\nSaving models...")


joblib.dump(
    vectorizer,
    MODELS_DIR / "tfidf_vectorizer.joblib",
)

joblib.dump(
    lr_model,
    MODELS_DIR / "logistic_regression.joblib",
)

joblib.dump(
    svm_model,
    MODELS_DIR / "linear_svm.joblib",
)

joblib.dump(
    scaler,
    MODELS_DIR / "linguistic_scaler.joblib",
)

joblib.dump(
    ling_model,
    MODELS_DIR / "linguistic_detector.joblib",
)


# ============================================================
# SAVE FEATURE LIST
# ============================================================

joblib.dump(
    LINGUISTIC_FEATURES,
    MODELS_DIR / "linguistic_features.joblib",
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 50)
print("PHASE 9 STEP 1 COMPLETE")
print("=" * 50)

print("\nSaved models:")

for file in sorted(MODELS_DIR.iterdir()):
    print(" ", file)

print("\nModels are ready for the interactive detector.")