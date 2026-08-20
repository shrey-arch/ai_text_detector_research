import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


RESULTS_DIR = Path("results")

INPUT_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_changes.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "phase7_feature_detector_relationships.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading individual feature-change data...")

df = pd.read_csv(INPUT_FILE)

print("Rows:", len(df))


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
    "original_id",
    "humanization_level",
    "actual_edit_percentage",
    "linguistic_ai_probability"
]

missing = [
    column
    for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# FEATURE LIST
# ============================================================

feature_columns = [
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


# ============================================================
# CHECK CHANGE COLUMNS
# ============================================================

change_columns = []

for feature in feature_columns:

    column = f"{feature}_change"

    if column in df.columns:
        change_columns.append(column)


print(
    "Feature change columns found:",
    len(change_columns)
)


# ============================================================
# BASIC DETECTOR STATISTICS
# ============================================================

print("\n========================================")
print("DETECTOR PROBABILITY")
print("========================================")

print(
    df.groupby(
        "humanization_level"
    )[
        "linguistic_ai_probability"
    ].agg(
        ["count", "mean", "median", "std"]
    )
)


# ============================================================
# WITHIN-LEVEL CORRELATIONS
# ============================================================

print("\n========================================")
print("WITHIN-LEVEL FEATURE / DETECTOR ANALYSIS")
print("========================================")

results = []


for change_column in change_columns:

    feature = change_column.replace(
        "_change",
        ""
    )

    level_correlations = []

    for level in sorted(
        df["humanization_level"].unique()
    ):

        subset = df[
            df["humanization_level"] == level
        ][
            [
                change_column,
                "linguistic_ai_probability"
            ]
        ].dropna()

        # Need enough observations
        if len(subset) < 20:
            continue

        # A feature can have zero variance at some levels.
        if subset[change_column].nunique() < 2:
            continue

        if subset[
            "linguistic_ai_probability"
        ].nunique() < 2:
            continue

        rho, p = spearmanr(
            subset[change_column],
            subset[
                "linguistic_ai_probability"
            ]
        )

        level_correlations.append(
            {
                "level": level,
                "rho": rho,
                "p": p,
                "n": len(subset)
            }
        )


    if not level_correlations:
        continue


    level_df = pd.DataFrame(
        level_correlations
    )


    # Mean within-level correlation
    mean_rho = level_df["rho"].mean()

    median_rho = level_df["rho"].median()

    # Fisher-like direction consistency
    positive_levels = (
        (level_df["rho"] > 0).sum()
    )

    negative_levels = (
        (level_df["rho"] < 0).sum()
    )

    total_levels = len(level_df)

    # Mean absolute correlation
    mean_abs_rho = (
        level_df["rho"].abs().mean()
    )


    results.append(
        {
            "feature": feature,

            "levels_analyzed":
                total_levels,

            "mean_within_level_rho":
                mean_rho,

            "median_within_level_rho":
                median_rho,

            "mean_absolute_rho":
                mean_abs_rho,

            "positive_levels":
                positive_levels,

            "negative_levels":
                negative_levels,

            "direction_consistency":
                max(
                    positive_levels,
                    negative_levels
                ) / total_levels
        }
    )


results_df = pd.DataFrame(
    results
)


# ============================================================
# RANK FEATURES
# ============================================================

results_df[
    "relationship_strength"
] = results_df[
    "mean_absolute_rho"
]

results_df = results_df.sort_values(
    "relationship_strength",
    ascending=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\nTop features associated with "
    "linguistic detector probability:"
)

print(
    results_df[
        [
            "feature",
            "mean_within_level_rho",
            "median_within_level_rho",
            "mean_absolute_rho",
            "direction_consistency",
            "positive_levels",
            "negative_levels"
        ]
    ]
    .head(20)
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.4f}"
    )
)


# ============================================================
# LEVEL-SPECIFIC DETAILS FOR TOP FEATURES
# ============================================================

top_features = results_df[
    "feature"
].head(10).tolist()


print(
    "\n========================================"
)

print(
    "TOP FEATURE RELATIONSHIPS BY LEVEL"
)

print(
    "========================================"
)


detail_rows = []


for feature in top_features:

    change_column = (
        f"{feature}_change"
    )

    for level in sorted(
        df["humanization_level"].unique()
    ):

        subset = df[
            df["humanization_level"] == level
        ][
            [
                change_column,
                "linguistic_ai_probability"
            ]
        ].dropna()

        if len(subset) < 20:
            continue

        if subset[change_column].nunique() < 2:
            continue

        if subset[
            "linguistic_ai_probability"
        ].nunique() < 2:
            continue

        rho, p = spearmanr(
            subset[change_column],
            subset[
                "linguistic_ai_probability"
            ]
        )

        detail_rows.append(
            {
                "feature": feature,
                "humanization_level": level,
                "n": len(subset),
                "spearman_rho": rho,
                "p_value": p
            }
        )


details = pd.DataFrame(
    detail_rows
)

print(
    details.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.4f}"
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

detail_file = (
    RESULTS_DIR /
    "phase7_feature_detector_relationships_by_level.csv"
)

details.to_csv(
    detail_file,
    index=False
)


print(
    "\n========================================"
)

print(
    "PHASE 7 STEP 3 COMPLETE"
)

print(
    "========================================"
)

print(
    "Saved:",
    OUTPUT_FILE
)

print(
    "Saved:",
    detail_file
)

print(
    "\nInterpretation:"
)

print(
    "These are within-humanization-level "
    "associations, reducing the risk that "
    "the result is simply caused by increasing "
    "modification level."
)