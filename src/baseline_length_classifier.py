import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def prepare_features(df):
    """Create structural features only. No actual text content is used."""

    df = df.copy()

    df["char_count"] = df["text"].astype(str).str.len()

    df["word_count"] = (
        df["text"]
        .astype(str)
        .str.split()
        .str.len()
    )

    df["sentence_count"] = (
        df["text"]
        .astype(str)
        .str.count(r"[.!?]")
        .clip(lower=1)
    )

    df["avg_words_per_sentence"] = (
        df["word_count"] / df["sentence_count"]
    )

    # Only structural information
    features = [
        "char_count",
        "word_count",
        "sentence_count",
        "avg_words_per_sentence"
    ]

    X = df[features]
    y = df["label"]

    return X, y


def evaluate_model(name, X, y):

    print("\n========================================")
    print(name)
    print("========================================")

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=SEED
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("\nAccuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1       :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Human", "AI"]
        )
    )

    return {
        "dataset": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    }


# ============================================================
# LOAD DATA
# ============================================================

print("Loading datasets...")

natural = pd.read_csv(
    DATA_DIR / "natural_sample_40k.csv"
)

controlled = pd.read_csv(
    DATA_DIR / "length_controlled_sample.csv"
)

print("Natural rows:", len(natural))
print("Controlled rows:", len(controlled))


# ============================================================
# PREPARE FEATURES
# ============================================================

X_natural, y_natural = prepare_features(natural)
X_controlled, y_controlled = prepare_features(controlled)


# ============================================================
# TRAIN/EVALUATE
# ============================================================

results = []

results.append(
    evaluate_model(
        "NATURAL DATASET — LENGTH ONLY",
        X_natural,
        y_natural
    )
)

results.append(
    evaluate_model(
        "LENGTH-CONTROLLED DATASET — LENGTH ONLY",
        X_controlled,
        y_controlled
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

output_path = (
    RESULTS_DIR /
    "length_only_baseline.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n========================================")
print("RESULTS SAVED")
print("========================================")

print(results_df)

print("\nSaved:", output_path)