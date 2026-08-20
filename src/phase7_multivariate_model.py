import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance


RESULTS_DIR = Path("results")

INPUT_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_changes.csv"
)

OUTPUT_COEFFICIENTS = (
    RESULTS_DIR /
    "phase7_multivariate_coefficients.csv"
)

OUTPUT_PREDICTIONS = (
    RESULTS_DIR /
    "phase7_multivariate_predictions.csv"
)

OUTPUT_SUMMARY = (
    RESULTS_DIR /
    "phase7_multivariate_summary.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading individual feature-change data...")

df = pd.read_csv(INPUT_FILE)

print("Rows:", len(df))


# ============================================================
# TARGET
# ============================================================

target = "linguistic_ai_probability"

if target not in df.columns:
    raise ValueError(
        f"Missing target column: {target}"
    )


# ============================================================
# FEATURES
# ============================================================

feature_names = [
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
    "max_dependency_depth"
]


change_features = [
    f"{feature}_change"
    for feature in feature_names
    if f"{feature}_change" in df.columns
]


print(
    "Feature-change variables:",
    len(change_features)
)


# ============================================================
# ADD HUMANIZATION LEVEL
# ============================================================

# We explicitly include modification level so the model
# does not confuse "overall amount of editing" with
# individual linguistic changes.

df["humanization_level"] = (
    df["humanization_level"]
)


model_features = (
    change_features +
    ["humanization_level"]
)


# ============================================================
# PREPARE DATA
# ============================================================

model_data = df[
    model_features +
    [target]
].copy()

model_data = model_data.replace(
    [np.inf, -np.inf],
    np.nan
)

model_data = model_data.dropna(
    subset=[target]
)

X = model_data[
    model_features
]

y = model_data[
    target
]


print(
    "\nUsable rows:",
    len(model_data)
)


# ============================================================
# PIPELINE
# ============================================================

pipeline = Pipeline(
    [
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
            "model",
            Ridge(
                alpha=10.0
            )
        )
    ]
)


# ============================================================
# GROUPED CROSS-VALIDATION
# ============================================================

# Keep all modifications of the same original text
# in the same fold. This prevents leakage between
# versions of the same source text.

groups = df.loc[
    model_data.index,
    "original_id"
]

groups = groups.values


print(
    "\nRunning grouped cross-validation..."
)

gkf = GroupKFold(
    n_splits=5
)

cv_scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=gkf,
    groups=groups,
    scoring="r2"
)


print(
    "\nCross-validation R²:"
)

for i, score in enumerate(
    cv_scores,
    start=1
):

    print(
        f"Fold {i}: {score:.4f}"
    )


print(
    f"Mean R²: "
    f"{cv_scores.mean():.4f}"
)

print(
    f"Std R²: "
    f"{cv_scores.std():.4f}"
)


# ============================================================
# FIT FULL MODEL
# ============================================================

print(
    "\nTraining final multivariate model..."
)

pipeline.fit(
    X,
    y
)


# ============================================================
# PREDICTIONS
# ============================================================

predictions = pipeline.predict(
    X
)

r2 = r2_score(
    y,
    predictions
)

mae = mean_absolute_error(
    y,
    predictions
)


print(
    "\n========================================"
)

print(
    "MULTIVARIATE MODEL RESULTS"
)

print(
    "========================================"
)

print(
    f"Training R² : {r2:.4f}"
)

print(
    f"Training MAE: {mae:.4f}"
)

print(
    f"CV R²       : {cv_scores.mean():.4f}"
)


# ============================================================
# COEFFICIENTS
# ============================================================

model = pipeline.named_steps[
    "model"
]

coefficients = model.coef_

coefficient_df = pd.DataFrame(
    {
        "feature":
            model_features,

        "standardized_coefficient":
            coefficients,

        "absolute_coefficient":
            np.abs(coefficients)
    }
)

coefficient_df = coefficient_df.sort_values(
    "absolute_coefficient",
    ascending=False
)


print(
    "\n========================================"
)

print(
    "TOP MULTIVARIATE FEATURES"
)

print(
    "========================================"
)

print(
    coefficient_df
    .head(20)
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.5f}"
    )
)


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

print(
    "\nCalculating permutation importance..."
)

importance = permutation_importance(
    pipeline,
    X,
    y,
    n_repeats=10,
    random_state=42,
    scoring="r2"
)

importance_df = pd.DataFrame(
    {
        "feature":
            model_features,

        "permutation_importance_mean":
            importance.importances_mean,

        "permutation_importance_std":
            importance.importances_std
    }
)

importance_df = importance_df.sort_values(
    "permutation_importance_mean",
    ascending=False
)


print(
    "\n========================================"
)

print(
    "PERMUTATION IMPORTANCE"
)

print(
    "========================================"
)

print(
    importance_df
    .head(20)
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.5f}"
    )
)


# ============================================================
# PREDICTION OUTPUT
# ============================================================

prediction_df = df.loc[
    model_data.index,
    [
        "original_id",
        "humanization_level",
        "actual_edit_percentage"
    ]
].copy()

prediction_df[
    "actual_ai_probability"
] = y.values

prediction_df[
    "predicted_ai_probability"
] = predictions

prediction_df[
    "prediction_error"
] = (
    prediction_df[
        "actual_ai_probability"
    ]
    -
    prediction_df[
        "predicted_ai_probability"
    ]
)


# ============================================================
# SAVE
# ============================================================

coefficient_df.to_csv(
    OUTPUT_COEFFICIENTS,
    index=False
)

importance_df.to_csv(
    RESULTS_DIR /
    "phase7_multivariate_permutation_importance.csv",
    index=False
)

prediction_df.to_csv(
    OUTPUT_PREDICTIONS,
    index=False
)


summary = pd.DataFrame(
    [
        {
            "n_rows":
                len(model_data),

            "n_original_texts":
                model_data.index.to_series().map(
                    df["original_id"]
                ).nunique(),

            "n_features":
                len(model_features),

            "training_r2":
                r2,

            "training_mae":
                mae,

            "cv_mean_r2":
                cv_scores.mean(),

            "cv_std_r2":
                cv_scores.std(),

            "cv_min_r2":
                cv_scores.min(),

            "cv_max_r2":
                cv_scores.max()
        }
    ]
)

summary.to_csv(
    OUTPUT_SUMMARY,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print(
    "\n========================================"
)

print(
    "PHASE 7 STEP 4 COMPLETE"
)

print(
    "========================================"
)

print(
    "\nSaved:"
)

print(
    OUTPUT_COEFFICIENTS
)

print(
    RESULTS_DIR /
    "phase7_multivariate_permutation_importance.csv"
)

print(
    OUTPUT_PREDICTIONS
)

print(
    OUTPUT_SUMMARY
)