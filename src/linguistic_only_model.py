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
    confusion_matrix
)

SEED = 42

LEXICAL_PATH = Path(
    "results/lexical_features.csv"
)

SYNTACTIC_PATH = Path(
    "results/syntactic_features.csv"
)

RESULTS_DIR = Path("results")

print("Loading feature files...")

lexical = pd.read_csv(
    LEXICAL_PATH
)

syntactic = pd.read_csv(
    SYNTACTIC_PATH
)

print("Lexical rows:", len(lexical))
print("Syntactic rows:", len(syntactic))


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


# Remove direct length features
length_features = {
    "sentence_count",
    "avg_sentence_length",
    "sentence_length_std",
    "sentence_length_min",
    "sentence_length_max"
}

syntactic_features = [
    col
    for col in syntactic_features
    if col not in length_features
]


print("\nFeatures being used:")

print("\nLexical:")
print(lexical_features)

print("\nSyntactic:")
print(syntactic_features)


# ============================================================
# BUILD X
# ============================================================

X_lexical = lexical[
    lexical_features
].reset_index(drop=True)

X_syntactic = syntactic[
    syntactic_features
].reset_index(drop=True)

X = pd.concat(
    [
        X_lexical,
        X_syntactic
    ],
    axis=1
)

y = lexical[
    "label"
].reset_index(drop=True)


print("\nTotal linguistic features:", X.shape[1])


# ============================================================
# SPLIT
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
            max_iter=3000,
            random_state=SEED
        )
    )
])


print("\nTraining linguistic-only model...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# EVALUATE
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
print("LINGUISTIC-ONLY RESULTS")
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


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

classifier = model.named_steps[
    "classifier"
]

importance = pd.DataFrame({
    "feature": X.columns,
    "coefficient":
        classifier.coef_[0]
})

importance["absolute_coefficient"] = (
    importance["coefficient"].abs()
)

importance = importance.sort_values(
    "absolute_coefficient",
    ascending=False
)

print("\n========================================")
print("TOP LINGUISTIC FEATURES")
print("========================================")

print(
    importance.head(20).to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results = pd.DataFrame([{
    "model":
        "linguistic_only",

    "feature_count":
        X.shape[1],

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
}])

results.to_csv(
    RESULTS_DIR /
    "linguistic_only_results.csv",
    index=False
)

importance.to_csv(
    RESULTS_DIR /
    "linguistic_only_importance.csv",
    index=False
)

print("\nResults saved.")