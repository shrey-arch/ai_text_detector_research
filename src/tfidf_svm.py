import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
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

DATA_PATH = Path(
    "data/length_controlled_sample.csv"
)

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

print("\nClass distribution:")
print(df["source"].value_counts())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].astype(str),
    df["label"],
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# TF-IDF
# ============================================================

print("\nBuilding TF-IDF representation...")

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

print(
    "Training matrix:",
    X_train_tfidf.shape
)

print(
    "Testing matrix:",
    X_test_tfidf.shape
)


# ============================================================
# LINEAR SVM
# ============================================================

print("\nTraining Linear SVM...")

model = LinearSVC(
    C=1.0,
    random_state=SEED,
    max_iter=5000
)

model.fit(
    X_train_tfidf,
    y_train
)


# ============================================================
# PREDICTIONS
# ============================================================

predictions = model.predict(
    X_test_tfidf
)

# LinearSVC does not provide predict_proba().
# decision_function gives a continuous score suitable
# for ROC-AUC.

decision_scores = model.decision_function(
    X_test_tfidf
)


# ============================================================
# METRICS
# ============================================================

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
    decision_scores
)


print("\n========================================")
print("TF-IDF + LINEAR SVM")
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

feature_names = (
    vectorizer
    .get_feature_names_out()
)

coefficients = model.coef_[0]

importance = pd.DataFrame({

    "feature":
        feature_names,

    "coefficient":
        coefficients,

    "absolute_coefficient":
        np.abs(coefficients)
})


top_ai = importance.sort_values(
    "coefficient",
    ascending=False
).head(25)

top_human = importance.sort_values(
    "coefficient",
    ascending=True
).head(25)


print("\n========================================")
print("TOP AI-ASSOCIATED TERMS")
print("========================================")

print(
    top_ai[
        ["feature", "coefficient"]
    ].to_string(
        index=False
    )
)


print("\n========================================")
print("TOP HUMAN-ASSOCIATED TERMS")
print("========================================")

print(
    top_human[
        ["feature", "coefficient"]
    ].to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results = pd.DataFrame([{

    "model":
        "TF-IDF + Linear SVM",

    "dataset":
        "length_controlled",

    "accuracy":
        accuracy,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "roc_auc":
        auc,

    "features":
        len(feature_names)

}])


results.to_csv(
    RESULTS_DIR /
    "tfidf_svm_results.csv",
    index=False
)

importance.to_csv(
    RESULTS_DIR /
    "tfidf_svm_feature_importance.csv",
    index=False
)

print("\nResults saved to results/")