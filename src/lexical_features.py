import re
import pandas as pd
import numpy as np

from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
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


# ============================================================
# STOPWORDS
# ============================================================

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then",
    "of", "to", "in", "on", "for", "with", "as", "by",
    "at", "from", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does",
    "did", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "you", "your",
    "he", "she", "his", "her", "i", "me", "my"
}


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(text):

    text = str(text)

    # Words
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

    if not words:
        return {
            "type_token_ratio": 0,
            "unique_word_ratio": 0,
            "avg_word_length": 0,
            "word_length_std": 0,
            "repetition_ratio": 0,
            "stopword_ratio": 0,
            "punctuation_density": 0,
            "comma_density": 0,
            "question_density": 0,
            "exclamation_density": 0,
            "digit_density": 0,
            "uppercase_density": 0,
        }

    word_count = len(words)

    counter = Counter(words)

    unique_words = len(counter)

    # --------------------------------------------------------
    # Vocabulary diversity
    # --------------------------------------------------------

    type_token_ratio = unique_words / word_count

    unique_word_ratio = unique_words / word_count

    # --------------------------------------------------------
    # Word length
    # --------------------------------------------------------

    word_lengths = np.array([
        len(word) for word in words
    ])

    avg_word_length = word_lengths.mean()

    word_length_std = word_lengths.std()

    # --------------------------------------------------------
    # Repetition
    # --------------------------------------------------------

    repeated_tokens = sum(
        count - 1
        for count in counter.values()
        if count > 1
    )

    repetition_ratio = repeated_tokens / word_count

    # --------------------------------------------------------
    # Stopwords
    # --------------------------------------------------------

    stopword_count = sum(
        word in STOPWORDS
        for word in words
    )

    stopword_ratio = stopword_count / word_count

    # --------------------------------------------------------
    # Character-level features
    # --------------------------------------------------------

    char_count = max(len(text), 1)

    punctuation_count = len(
        re.findall(r"[^\w\s]", text)
    )

    comma_count = text.count(",")

    question_count = text.count("?")

    exclamation_count = text.count("!")

    digit_count = len(
        re.findall(r"\d", text)
    )

    uppercase_count = len(
        re.findall(r"[A-Z]", text)
    )

    alphabetic_count = len(
        re.findall(r"[A-Za-z]", text)
    )

    punctuation_density = (
        punctuation_count / char_count
    )

    comma_density = (
        comma_count / char_count
    )

    question_density = (
        question_count / char_count
    )

    exclamation_density = (
        exclamation_count / char_count
    )

    digit_density = (
        digit_count / char_count
    )

    uppercase_density = (
        uppercase_count /
        max(alphabetic_count, 1)
    )

    return {
        "type_token_ratio": type_token_ratio,
        "unique_word_ratio": unique_word_ratio,
        "avg_word_length": avg_word_length,
        "word_length_std": word_length_std,
        "repetition_ratio": repetition_ratio,
        "stopword_ratio": stopword_ratio,
        "punctuation_density": punctuation_density,
        "comma_density": comma_density,
        "question_density": question_density,
        "exclamation_density": exclamation_density,
        "digit_density": digit_density,
        "uppercase_density": uppercase_density,
    }


# ============================================================
# LOAD DATA
# ============================================================

print("Loading controlled dataset...")

df = pd.read_csv(DATA_PATH)

print("Rows:", len(df))

print("\nClass distribution:")
print(df["source"].value_counts())


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting lexical features...")

feature_rows = []

for i, text in enumerate(df["text"]):

    feature_rows.append(
        extract_features(text)
    )

    if (i + 1) % 5000 == 0:
        print(
            f"Processed {i + 1}/{len(df)}"
        )


features_df = pd.DataFrame(
    feature_rows
)

features_df["label"] = df["label"].values


print("\nFeature matrix:")
print(features_df.head())

print("\nFeatures:")
print(
    list(
        features_df.columns[
            :-1
        ]
    )
)


# ============================================================
# FEATURE STATISTICS
# ============================================================

print("\n========================================")
print("FEATURE STATISTICS")
print("========================================")

feature_columns = [
    col
    for col in features_df.columns
    if col != "label"
]

statistics = []

for feature in feature_columns:

    human_values = features_df.loc[
        features_df["label"] == 0,
        feature
    ]

    ai_values = features_df.loc[
        features_df["label"] == 1,
        feature
    ]

    statistics.append({
        "feature": feature,
        "human_mean": human_values.mean(),
        "ai_mean": ai_values.mean(),
        "human_median": human_values.median(),
        "ai_median": ai_values.median(),
        "difference": (
            ai_values.mean()
            -
            human_values.mean()
        )
    })


statistics_df = pd.DataFrame(
    statistics
)

print(statistics_df.to_string(index=False))


# ============================================================
# TRAIN / TEST SPLIT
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
        SimpleImputer(strategy="median")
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


print("\nTraining lexical classifier...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(X_test)

probabilities = (
    model.predict_proba(X_test)[:, 1]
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
print("LEXICAL MODEL RESULTS")
print("========================================")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1       :", round(f1, 4))
print("ROC-AUC  :", round(auc, 4))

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
    "feature": feature_columns,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(
        coefficients
    )
})

importance_df = importance_df.sort_values(
    "absolute_coefficient",
    ascending=False
)


print("\n========================================")
print("FEATURE IMPORTANCE")
print("========================================")

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

features_output = (
    RESULTS_DIR /
    "lexical_features.csv"
)

features_df.to_csv(
    features_output,
    index=False
)


statistics_output = (
    RESULTS_DIR /
    "lexical_feature_statistics.csv"
)

statistics_df.to_csv(
    statistics_output,
    index=False
)


model_output = (
    RESULTS_DIR /
    "lexical_model_results.csv"
)

pd.DataFrame([{
    "dataset": "length_controlled",
    "model": "logistic_regression_lexical",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": auc
}]).to_csv(
    model_output,
    index=False
)


importance_output = (
    RESULTS_DIR /
    "lexical_feature_importance.csv"
)

importance_df.to_csv(
    importance_output,
    index=False
)


print("\nResults saved:")
print(features_output)
print(statistics_output)
print(model_output)
print(importance_output)