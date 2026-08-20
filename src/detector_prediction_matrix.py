import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

SEED = 42

DATA_PATH = Path("data/length_controlled_sample.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df = df[
    ["text", "label", "source"]
].dropna(
    subset=["text", "label"]
).reset_index(drop=True)

print("Rows:", len(df))


# ============================================================
# EXACT SAME TRAIN/TEST SPLIT
# ============================================================

train_idx, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

print("Training:", len(train_df))
print("Testing :", len(test_df))


X_train = train_df["text"].astype(str)
X_test = test_df["text"].astype(str)

y_train = train_df["label"]
y_test = test_df["label"]


# ============================================================
# DETECTOR 1 — LINGUISTIC MODEL
# ============================================================

print("\nTraining linguistic detector...")

lexical_features = [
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
    "uppercase_density"
]

syntactic_features = [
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

lexical_df = pd.read_csv(
    RESULTS_DIR / "lexical_features.csv"
)

syntactic_df = pd.read_csv(
    RESULTS_DIR / "syntactic_features.csv"
)

# Both feature files correspond to the same
# original 40k dataset order.

linguistic_df = pd.concat(
    [
        lexical_df[lexical_features],
        syntactic_df[syntactic_features]
    ],
    axis=1
)

X_ling_train = linguistic_df.iloc[
    train_idx
]

X_ling_test = linguistic_df.iloc[
    test_idx
]

linguistic_model = Pipeline([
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

linguistic_model.fit(
    X_ling_train,
    y_train
)

ling_predictions = linguistic_model.predict(
    X_ling_test
)

ling_probabilities = (
    linguistic_model.predict_proba(
        X_ling_test
    )[:, 1]
)


# ============================================================
# DETECTOR 2 — TF-IDF LOGISTIC REGRESSION
# ============================================================

print("\nTraining TF-IDF Logistic Regression...")

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    max_features=100000,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)

lr_model = LogisticRegression(
    max_iter=2000,
    C=2.0,
    random_state=SEED
)

lr_model.fit(
    X_train_tfidf,
    y_train
)

lr_predictions = lr_model.predict(
    X_test_tfidf
)

lr_probabilities = (
    lr_model.predict_proba(
        X_test_tfidf
    )[:, 1]
)


# ============================================================
# DETECTOR 3 — TF-IDF LINEAR SVM
# ============================================================

print("\nTraining TF-IDF Linear SVM...")

svm_model = LinearSVC(
    C=1.0,
    random_state=SEED,
    max_iter=5000
)

svm_model.fit(
    X_train_tfidf,
    y_train
)

svm_predictions = svm_model.predict(
    X_test_tfidf
)

svm_scores = svm_model.decision_function(
    X_test_tfidf
)


# ============================================================
# BUILD PREDICTION MATRIX
# ============================================================

print("\nBuilding prediction matrix...")

predictions = pd.DataFrame({

    "text": X_test.values,

    "actual":
        y_test.values,

    "source":
        test_df["source"].values,

    "linguistic_prediction":
        ling_predictions,

    "tfidf_lr_prediction":
        lr_predictions,

    "tfidf_svm_prediction":
        svm_predictions,

    "linguistic_probability":
        ling_probabilities,

    "tfidf_lr_probability":
        lr_probabilities,

    "tfidf_svm_score":
        svm_scores
})


# ============================================================
# CORRECTNESS
# ============================================================

predictions["linguistic_correct"] = (
    predictions["linguistic_prediction"]
    == predictions["actual"]
)

predictions["tfidf_lr_correct"] = (
    predictions["tfidf_lr_prediction"]
    == predictions["actual"]
)

predictions["tfidf_svm_correct"] = (
    predictions["tfidf_svm_prediction"]
    == predictions["actual"]
)


# ============================================================
# AGREEMENT PATTERN
# ============================================================

def agreement_pattern(row):

    values = [
        row["linguistic_prediction"],
        row["tfidf_lr_prediction"],
        row["tfidf_svm_prediction"]
    ]

    if values[0] == values[1] == values[2]:
        return "unanimous"

    return "disagreement"


predictions["agreement"] = predictions.apply(
    agreement_pattern,
    axis=1
)


def prediction_pattern(row):

    return (
        f"L={int(row['linguistic_prediction'])}_"
        f"LR={int(row['tfidf_lr_prediction'])}_"
        f"SVM={int(row['tfidf_svm_prediction'])}"
    )


predictions["prediction_pattern"] = predictions.apply(
    prediction_pattern,
    axis=1
)


# ============================================================
# NUMBER OF DETECTORS CORRECT
# ============================================================

predictions["num_correct"] = (
    predictions[
        [
            "linguistic_correct",
            "tfidf_lr_correct",
            "tfidf_svm_correct"
        ]
    ]
    .sum(axis=1)
)


# ============================================================
# SPECIAL CASES
# ============================================================

predictions["all_correct"] = (
    predictions["num_correct"] == 3
)

predictions["all_wrong"] = (
    predictions["num_correct"] == 0
)

predictions["only_one_correct"] = (
    predictions["num_correct"] == 1
)

predictions["only_two_correct"] = (
    predictions["num_correct"] == 2
)


# ============================================================
# SUMMARY
# ============================================================

total = len(predictions)

unanimous = (
    predictions["agreement"]
    == "unanimous"
).sum()

disagreement = total - unanimous

print("\n========================================")
print("DETECTOR DISAGREEMENT SUMMARY")
print("========================================")

print(
    f"Total test texts : {total}"
)

print(
    f"Unanimous        : {unanimous}"
)

print(
    f"Disagreement     : {disagreement}"
)

print(
    f"Unanimous %      : "
    f"{unanimous / total:.4f}"
)

print(
    f"Disagreement %   : "
    f"{disagreement / total:.4f}"
)


print("\nPrediction patterns:")

print(
    predictions[
        "prediction_pattern"
    ].value_counts()
)


print("\nNumber of detectors correct:")

print(
    predictions[
        "num_correct"
    ].value_counts()
    .sort_index()
)


print("\nAll correct:",
      predictions["all_correct"].sum())

print("All wrong:",
      predictions["all_wrong"].sum())

print("Only one correct:",
      predictions["only_one_correct"].sum())

print("Only two correct:",
      predictions["only_two_correct"].sum())


# ============================================================
# SAVE FULL MATRIX
# ============================================================

prediction_path = (
    RESULTS_DIR /
    "detector_predictions.csv"
)

predictions.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# SAVE DISAGREEMENT ONLY
# ============================================================

disagreement_df = predictions[
    predictions["agreement"]
    == "disagreement"
].copy()

disagreement_path = (
    RESULTS_DIR /
    "detector_disagreements.csv"
)

disagreement_df.to_csv(
    disagreement_path,
    index=False
)


# ============================================================
# SUMMARY TABLE
# ============================================================

summary = pd.DataFrame({

    "category": [
        "total",
        "unanimous",
        "disagreement",
        "all_correct",
        "all_wrong",
        "only_one_correct",
        "only_two_correct"
    ],

    "count": [
        total,
        unanimous,
        disagreement,
        predictions["all_correct"].sum(),
        predictions["all_wrong"].sum(),
        predictions["only_one_correct"].sum(),
        predictions["only_two_correct"].sum()
    ]
})

summary["percentage"] = (
    summary["count"] / total * 100
)

summary_path = (
    RESULTS_DIR /
    "detector_disagreement_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


print("\nSaved:")
print(prediction_path)
print(disagreement_path)
print(summary_path)

print("\nPhase 4 Step 1 complete.")