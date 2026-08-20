import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import spacy


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

TRAIN_FILE = DATA_DIR / "length_controlled_sample.csv"


# ============================================================
# SETTINGS
# ============================================================

SAMPLES_PER_CLASS = 100
RANDOM_STATE = 42


# ============================================================
# LINGUISTIC FEATURES
# ============================================================

LINGUISTIC_FEATURES = joblib.load(
    MODELS_DIR / "linguistic_features.joblib"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("PHASE 9 STEP 3 — APPLICATION VALIDATION")
print("=" * 60)


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading saved detector models...")

vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

lr_model = joblib.load(
    MODELS_DIR / "logistic_regression.joblib"
)

svm_model = joblib.load(
    MODELS_DIR / "linear_svm.joblib"
)

scaler = joblib.load(
    MODELS_DIR / "linguistic_scaler.joblib"
)

ling_model = joblib.load(
    MODELS_DIR / "linguistic_detector.joblib"
)

print("All saved models loaded.")


# ============================================================
# LOAD SPACY
# ============================================================

print("\nLoading spaCy...")

nlp = spacy.load(
    "en_core_web_sm"
)

print("spaCy loaded.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_linguistic_features(text):

    doc = nlp(text)

    words = [
        token
        for token in doc
        if not token.is_space
        and not token.is_punct
    ]

    word_texts = [
        token.text
        for token in words
    ]

    word_count = len(words)

    if word_count == 0:
        return {
            feature: 0.0
            for feature in LINGUISTIC_FEATURES
        }

    # --------------------------------------------------------
    # Lexical
    # --------------------------------------------------------

    unique_words = len(
        set(
            word.lower()
            for word in word_texts
        )
    )

    type_token_ratio = (
        unique_words / word_count
    )

    word_lengths = [
        len(word)
        for word in word_texts
    ]

    avg_word_length = np.mean(
        word_lengths
    )

    word_length_std = np.std(
        word_lengths
    )

    repetition_ratio = (
        1 - type_token_ratio
    )

    stopword_ratio = (
        sum(token.is_stop for token in words)
        / word_count
    )

    # --------------------------------------------------------
    # Character / punctuation
    # --------------------------------------------------------

    total_chars = max(
        len(text),
        1
    )

    punctuation_density = (
        sum(token.is_punct for token in doc)
        / total_chars
    )

    comma_density = (
        text.count(",")
        / total_chars
    )

    question_density = (
        text.count("?")
        / total_chars
    )

    exclamation_density = (
        text.count("!")
        / total_chars
    )

    digit_density = (
        sum(char.isdigit() for char in text)
        / total_chars
    )

    uppercase_density = (
        sum(char.isupper() for char in text)
        / total_chars
    )

    # --------------------------------------------------------
    # POS
    # --------------------------------------------------------

    def pos_ratio(pos):

        return (
            sum(token.pos_ == pos for token in words)
            / word_count
        )

    noun_ratio = pos_ratio("NOUN")
    verb_ratio = pos_ratio("VERB")
    adjective_ratio = pos_ratio("ADJ")
    adverb_ratio = pos_ratio("ADV")
    pronoun_ratio = pos_ratio("PRON")
    determiner_ratio = pos_ratio("DET")
    preposition_ratio = pos_ratio("ADP")
    conjunction_ratio = pos_ratio("CCONJ")
    subordinator_ratio = pos_ratio("SCONJ")
    auxiliary_ratio = pos_ratio("AUX")
    proper_noun_ratio = pos_ratio("PROPN")
    number_ratio = pos_ratio("NUM")

    # --------------------------------------------------------
    # Dependencies
    # --------------------------------------------------------

    root_count = sum(
        token.dep_ == "ROOT"
        for token in words
    )

    subject_count = sum(
        token.dep_ in {
            "nsubj",
            "nsubjpass",
            "csubj",
            "csubjpass",
        }
        for token in words
    )

    object_count = sum(
        token.dep_ in {
            "dobj",
            "obj",
            "iobj",
        }
        for token in words
    )

    modifier_count = sum(
        token.dep_ in {
            "amod",
            "advmod",
            "nmod",
        }
        for token in words
    )

    prepositional_modifier_count = sum(
        token.dep_ in {
            "prep",
            "pobj",
        }
        for token in words
    )

    root_ratio = (
        root_count / word_count
    )

    subject_ratio = (
        subject_count / word_count
    )

    object_ratio = (
        object_count / word_count
    )

    modifier_ratio = (
        modifier_count / word_count
    )

    prepositional_modifier_ratio = (
        prepositional_modifier_count
        / word_count
    )

    # --------------------------------------------------------
    # Dependency depth
    # --------------------------------------------------------

    depths = []

    for token in words:

        depth = 0
        current = token

        while current.head != current:

            depth += 1
            current = current.head

            if depth > 100:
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

    return {
        "type_token_ratio":
            type_token_ratio,

        "avg_word_length":
            avg_word_length,

        "word_length_std":
            word_length_std,

        "repetition_ratio":
            repetition_ratio,

        "stopword_ratio":
            stopword_ratio,

        "punctuation_density":
            punctuation_density,

        "comma_density":
            comma_density,

        "question_density":
            question_density,

        "exclamation_density":
            exclamation_density,

        "digit_density":
            digit_density,

        "uppercase_density":
            uppercase_density,

        "noun_ratio":
            noun_ratio,

        "verb_ratio":
            verb_ratio,

        "adjective_ratio":
            adjective_ratio,

        "adverb_ratio":
            adverb_ratio,

        "pronoun_ratio":
            pronoun_ratio,

        "determiner_ratio":
            determiner_ratio,

        "preposition_ratio":
            preposition_ratio,

        "conjunction_ratio":
            conjunction_ratio,

        "subordinator_ratio":
            subordinator_ratio,

        "auxiliary_ratio":
            auxiliary_ratio,

        "proper_noun_ratio":
            proper_noun_ratio,

        "number_ratio":
            number_ratio,

        "root_ratio":
            root_ratio,

        "subject_ratio":
            subject_ratio,

        "object_ratio":
            object_ratio,

        "modifier_ratio":
            modifier_ratio,

        "prepositional_modifier_ratio":
            prepositional_modifier_ratio,

        "avg_dependency_depth":
            avg_dependency_depth,

        "max_dependency_depth":
            max_dependency_depth,
    }


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("\nLoading research dataset...")

base = pd.read_csv(
    TRAIN_FILE
)

print(
    "Total rows:",
    len(base)
)


# ============================================================
# SAMPLE KNOWN HUMAN / AI TEXT
# ============================================================

human = base[
    base["source"] == "human"
].sample(
    n=SAMPLES_PER_CLASS,
    random_state=RANDOM_STATE
)

ai = base[
    base["source"] == "ai"
].sample(
    n=SAMPLES_PER_CLASS,
    random_state=RANDOM_STATE
)

validation = pd.concat(
    [
        human,
        ai,
    ],
    ignore_index=True
)

validation = validation.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


print(
    "Validation samples:",
    len(validation)
)


# ============================================================
# PREDICTION
# ============================================================

results = []


for i, row in validation.iterrows():

    text = str(row["text"])

    true_label = (
        1
        if row["source"] == "ai"
        else 0
    )

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    X_text = vectorizer.transform(
        [text]
    )

    lr_prediction = int(
        lr_model.predict(X_text)[0]
    )

    lr_probability = float(
        lr_model.predict_proba(
            X_text
        )[0, 1]
    )

    svm_prediction = int(
        svm_model.predict(X_text)[0]
    )

    svm_score = float(
        svm_model.decision_function(
            X_text
        )[0]
    )

    svm_probability = float(
        1 / (1 + np.exp(-svm_score))
    )

    # --------------------------------------------------------
    # Linguistic
    # --------------------------------------------------------

    features = extract_linguistic_features(
        text
    )

    feature_df = pd.DataFrame(
        [features]
    )

    feature_df = feature_df[
        LINGUISTIC_FEATURES
    ]

    X_ling = scaler.transform(
        feature_df
    )

    linguistic_prediction = int(
        ling_model.predict(X_ling)[0]
    )

    linguistic_probability = float(
        ling_model.predict_proba(
            X_ling
        )[0, 1]
    )

    # --------------------------------------------------------
    # Panel
    # --------------------------------------------------------

    ai_votes = (
        lr_prediction
        + svm_prediction
        + linguistic_prediction
    )

    panel_prediction = (
        1
        if ai_votes >= 2
        else 0
    )

    mean_detector_score = np.mean(
        [
            lr_probability,
            svm_probability,
            linguistic_probability,
        ]
    )

    results.append(
        {
            "true_label":
                true_label,

            "source":
                row["source"],

            "original_index":
                row.name,

            "lr_prediction":
                lr_prediction,

            "lr_ai_probability":
                lr_probability,

            "svm_prediction":
                svm_prediction,

            "svm_ai_score":
                svm_probability,

            "linguistic_prediction":
                linguistic_prediction,

            "linguistic_ai_probability":
                linguistic_probability,

            "ai_votes":
                ai_votes,

            "panel_prediction":
                panel_prediction,

            "mean_detector_score":
                mean_detector_score,
        }
    )

    if (i + 1) % 25 == 0:

        print(
            f"Processed {i + 1}/{len(validation)}"
        )


results_df = pd.DataFrame(
    results
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    return {
        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "precision":
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "recall":
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "f1":
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            ),
    }


y_true = results_df[
    "true_label"
]


metrics = []


for detector, column in [
    (
        "TF-IDF Logistic Regression",
        "lr_prediction"
    ),
    (
        "TF-IDF Linear SVM",
        "svm_prediction"
    ),
    (
        "Linguistic Detector",
        "linguistic_prediction"
    ),
    (
        "Panel",
        "panel_prediction"
    ),
]:

    metric = calculate_metrics(
        y_true,
        results_df[column]
    )

    metric[
        "detector"
    ] = detector

    metrics.append(
        metric
    )


metrics_df = pd.DataFrame(
    metrics
)[
    [
        "detector",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]
]


# ============================================================
# CONFUSION MATRICES
# ============================================================

confusion_rows = []


for detector, column in [
    (
        "TF-IDF Logistic Regression",
        "lr_prediction"
    ),
    (
        "TF-IDF Linear SVM",
        "svm_prediction"
    ),
    (
        "Linguistic Detector",
        "linguistic_prediction"
    ),
    (
        "Panel",
        "panel_prediction"
    ),
]:

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        results_df[column],
        labels=[0, 1]
    ).ravel()

    confusion_rows.append(
        {
            "detector":
                detector,

            "true_human_pred_human":
                tn,

            "true_human_pred_ai":
                fp,

            "true_ai_pred_human":
                fn,

            "true_ai_pred_ai":
                tp,
        }
    )


confusion_df = pd.DataFrame(
    confusion_rows
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 APPLICATION VALIDATION RESULTS")
print("=" * 60)

print(
    "\nPerformance on known research samples:"
)

print(
    metrics_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


print(
    "\nConfusion matrices:"
)

print(
    confusion_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

RESULTS_DIR.mkdir(
    exist_ok=True
)


results_file = (
    RESULTS_DIR
    / "phase9_application_validation_predictions.csv"
)

metrics_file = (
    RESULTS_DIR
    / "phase9_application_validation_metrics.csv"
)

confusion_file = (
    RESULTS_DIR
    / "phase9_application_validation_confusion_matrices.csv"
)


results_df.to_csv(
    results_file,
    index=False
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

confusion_df.to_csv(
    confusion_file,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 STEP 3 COMPLETE")
print("=" * 60)

print("\nSaved:")

print(
    results_file
)

print(
    metrics_file
)

print(
    confusion_file
)

print(
    "\nThe interactive detector has now been "
    "validated against known research samples."
)