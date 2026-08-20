import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

TRAIN_FILE = (
    DATA_DIR / "length_controlled_sample.csv"
)

HUMANIZATION_FEATURE_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_results.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_detector_results.csv"
)


# ============================================================
# FEATURE LIST
# ============================================================

FEATURES = [

    # Lexical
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

    # Syntactic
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

    # Dependency
    "root_ratio",
    "subject_ratio",
    "object_ratio",
    "modifier_ratio",
    "prepositional_modifier_ratio",
    "avg_dependency_depth",
    "max_dependency_depth"
]


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

print("Loading original dataset...")

base = pd.read_csv(
    TRAIN_FILE
)

print(
    "Rows:",
    len(base)
)


# ============================================================
# LOAD HUMANIZATION FEATURES
# ============================================================

print("\nLoading humanization features...")

humanized = pd.read_csv(
    HUMANIZATION_FEATURE_FILE
)

print(
    "Rows:",
    len(humanized)
)


# ============================================================
# RECREATE TRAINING SPLIT
# ============================================================

train_idx, test_idx = train_test_split(
    range(len(base)),
    test_size=0.20,
    random_state=42,
    stratify=base["source"]
)


# ============================================================
# TRAINING FEATURES
# ============================================================

# The feature files generated earlier correspond
# row-for-row with length_controlled_sample.csv.

lexical = pd.read_csv(
    RESULTS_DIR /
    "lexical_features.csv"
)

syntactic = pd.read_csv(
    RESULTS_DIR /
    "syntactic_features.csv"
)


features = pd.concat(
    [
        lexical,
        syntactic
    ],
    axis=1
)

# Remove duplicate column names.

features = features.loc[
    :,
    ~features.columns.duplicated()
]


X = features[FEATURES]

y = (
    base["source"]
    .map({
        "human": 0,
        "ai": 1
    })
    .values
)


# ============================================================
# SCALE + TRAIN
# ============================================================

print("\nTraining linguistic detector...")

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X.iloc[list(train_idx)]
)

y_train = y[list(train_idx)]


model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model trained.")


# ============================================================
# PREPARE HUMANIZED FEATURES
# ============================================================

X_humanized = humanized[
    FEATURES
].copy()

X_humanized = (
    X_humanized
    .replace(
        [float("inf"), float("-inf")],
        0
    )
    .fillna(0)
)


X_humanized_scaled = (
    scaler.transform(
        X_humanized
    )
)


# ============================================================
# PREDICTIONS
# ============================================================

print(
    "\nRunning linguistic detector..."
)

predictions = model.predict(
    X_humanized_scaled
)

probabilities = (
    model.predict_proba(
        X_humanized_scaled
    )[:, 1]
)


humanized["linguistic_prediction"] = (
    predictions
)

humanized["linguistic_ai_probability"] = (
    probabilities
)


# ============================================================
# AGGREGATE RESULTS
# ============================================================

summary = (
    humanized
    .groupby(
        "humanization_level"
    )
    .agg(
        actual_edit_percentage=(
            "actual_edit_percentage",
            "mean"
        ),

        texts=(
            "original_id",
            "count"
        ),

        ai_detection_rate=(
            "linguistic_prediction",
            "mean"
        ),

        mean_ai_probability=(
            "linguistic_ai_probability",
            "mean"
        ),

        median_ai_probability=(
            "linguistic_ai_probability",
            "median"
        )
    )
    .reset_index()
)


# ============================================================
# DISPLAY
# ============================================================

print("\n========================================")
print("LINGUISTIC HUMANIZATION DETECTION")
print("========================================")

print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

summary.to_csv(
    OUTPUT_FILE,
    index=False
)


# Also save individual predictions.

individual_file = (
    RESULTS_DIR /
    "humanization_linguistic_predictions.csv"
)

humanized.to_csv(
    individual_file,
    index=False
)


print(
    "\nSaved:"
)

print(
    OUTPUT_FILE
)

print(
    individual_file
)

print(
    "\nPhase 6 Step 3B complete."
)