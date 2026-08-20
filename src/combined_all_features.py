import pandas as pd
import numpy as np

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
LEXICAL_PATH = Path("results/lexical_features.csv")
SYNTACTIC_PATH = Path("results/syntactic_features.csv")
RESULTS_DIR = Path("results")

print("Loading feature files...")

df = pd.read_csv(DATA_PATH)
lexical = pd.read_csv(LEXICAL_PATH)
syntactic = pd.read_csv(SYNTACTIC_PATH)

print("Dataset rows:", len(df))
print("Lexical rows:", len(lexical))
print("Syntactic rows:", len(syntactic))


# ============================================================
# STRUCTURAL FEATURES
# ============================================================

df["char_count"] = (
    df["text"].astype(str).str.len()
)

df["word_count"] = (
    df["text"]
    .astype(str)
    .str.split()
    .str.len()
)

df["sentence_count_structural"] = (
    df["text"]
    .astype(str)
    .str.count(r"[.!?]")
    .clip(lower=1)
)

df["avg_words_per_sentence"] = (
    df["word_count"] /
    df["sentence_count_structural"]
)

structural_features = [
    "char_count",
    "word_count",
    "sentence_count_structural",
    "avg_words_per_sentence"
]


# ============================================================
# LEXICAL FEATURES
# ============================================================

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


# ============================================================
# SYNTACTIC FEATURES
# ============================================================

syntactic_features = [
    col
    for col in syntactic.columns
    if col != "label"
]

# Remove sentence_count because we already have
# a structural sentence-count feature.
syntactic_features = [
    col
    for col in syntactic_features
    if col != "sentence_count"
]


# ============================================================
# BUILD FINAL FEATURE MATRIX
# ============================================================

X_structural = df[
    structural_features
].reset_index(drop=True)

X_lexical = lexical[
    lexical_features
].reset_index(drop=True)

X_syntactic = syntactic[
    syntactic_features
].reset_index(drop=True)

X = pd.concat(
    [
        X_structural,
        X_lexical,
        X_syntactic
    ],
    axis=1
)

y = df["label"].reset_index(drop=True)


print("\n========================================")
print("FEATURE MATRIX")
print("========================================")

print("Structural features:", len(structural_features))
print("Lexical features:", len(lexical_features))
print("Syntactic features:", len(syntactic_features))
print("Total features:", X.shape[1])


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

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
            max_iter=3000,
            random_state=SEED
        )
    )
])

print("\nTraining combined model...")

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
print("COMBINED MODEL RESULTS")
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
        target_names=["Human", "AI"]
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

classifier = model.named_steps[
    "classifier"
]

coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "feature": X.columns,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(coefficients)
})

importance = importance.sort_values(
    "absolute_coefficient",
    ascending=False
)

print("\n========================================")
print("TOP FEATURE IMPORTANCE")
print("========================================")

print(
    importance.head(20).to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame([{
    "dataset": "length_controlled",
    "model": "structural_plus_lexical_plus_syntactic",
    "features": X.shape[1],
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": auc
}])

results.to_csv(
    RESULTS_DIR /
    "combined_all_features_results.csv",
    index=False
)

importance.to_csv(
    RESULTS_DIR /
    "combined_all_features_importance.csv",
    index=False
)

print("\nResults saved.")


# ============================================================
# BENCHMARK SUMMARY
# ============================================================

print("\n========================================")
print("CURRENT BENCHMARK")
print("========================================")

print(
    "Structural ROC-AUC : 0.6909"
)

print(
    "Lexical ROC-AUC    : 0.6967"
)

print(
    "Syntactic ROC-AUC  : 0.7878"
)

print(
    "Combined ROC-AUC   :",
    round(auc, 4)
)