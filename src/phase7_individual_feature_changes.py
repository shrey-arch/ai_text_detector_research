import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


RESULTS_DIR = Path("results")

FEATURE_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_results.csv"
)

DETECTION_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_detector_results.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_changes.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_summary.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading humanization features...")

features = pd.read_csv(FEATURE_FILE)

print(
    "Feature rows:",
    len(features)
)

print("\nColumns:")
print(features.columns.tolist())


print("\nLoading detector predictions...")

predictions = pd.read_csv(DETECTION_FILE)

print(
    "Prediction rows:",
    len(predictions)
)


# ============================================================
# IDENTIFY ID COLUMN
# ============================================================

possible_id_columns = [
    "original_id",
    "id",
    "text_id"
]

id_column = None

for column in possible_id_columns:
    if column in features.columns:
        id_column = column
        break

if id_column is None:
    raise ValueError(
        "Could not find original text ID column."
    )

print(
    "\nUsing ID column:",
    id_column
)


# ============================================================
# FEATURE COLUMNS
# ============================================================

metadata_columns = [
    id_column,
    "humanization_level",
    "actual_edit_percentage"
]

feature_columns = [
    column
    for column in features.columns
    if column not in metadata_columns
]


print(
    "\nNumber of linguistic features:",
    len(feature_columns)
)


# ============================================================
# IDENTIFY DETECTION COLUMNS
# ============================================================

print("\nDetection columns:")
print(predictions.columns.tolist())


# ============================================================
# MERGE DETECTOR OUTPUT
# ============================================================

# The linguistic detector results are aggregated by level,
# so we use its mean probability only if individual
# probabilities are available elsewhere.
#
# Prefer the prediction-level file if available.

prediction_file = (
    RESULTS_DIR /
    "humanization_linguistic_predictions.csv"
)

if prediction_file.exists():

    print(
        "\nIndividual prediction file found:"
    )

    individual_predictions = pd.read_csv(
        prediction_file
    )

    print(
        "Prediction rows:",
        len(individual_predictions)
    )

else:

    individual_predictions = None

    print(
        "\nWARNING: Individual prediction file "
        "not found."
    )


# ============================================================
# CHECK PREDICTION ID
# ============================================================

if individual_predictions is not None:

    prediction_id = None

    for column in possible_id_columns:

        if column in individual_predictions.columns:
            prediction_id = column
            break

    if prediction_id is None:

        print(
            "WARNING: No matching ID found "
            "in prediction file."
        )

        individual_predictions = None


# ============================================================
# BUILD BASE FEATURE DATASET
# ============================================================

base_columns = (
    [id_column]
    +
    [
        "humanization_level",
        "actual_edit_percentage"
    ]
    +
    feature_columns
)

data = features[
    base_columns
].copy()


# ============================================================
# SPLIT ORIGINAL AND MODIFIED TEXTS
# ============================================================

originals = data[
    data["humanization_level"] == 0
].copy()

modified = data[
    data["humanization_level"] > 0
].copy()


print(
    "\nOriginal texts:",
    len(originals)
)

print(
    "Modified texts:",
    len(modified)
)


# ============================================================
# PREPARE ORIGINAL FEATURES
# ============================================================

original_feature_columns = [
    id_column
] + feature_columns

originals = originals[
    original_feature_columns
].copy()

originals = originals.rename(
    columns={
        feature:
            f"{feature}_original"
        for feature in feature_columns
    }
)


# ============================================================
# MERGE EACH MODIFIED TEXT WITH ITS ORIGINAL
# ============================================================

changes = pd.merge(
    modified,
    originals,
    on=id_column,
    how="inner"
)


print(
    "\nMatched individual trajectories:",
    len(changes)
)


# ============================================================
# CALCULATE FEATURE CHANGES
# ============================================================

change_columns = []

for feature in feature_columns:

    original_column = (
        f"{feature}_original"
    )

    change_column = (
        f"{feature}_change"
    )

    changes[change_column] = (
        changes[feature]
        -
        changes[original_column]
    )

    change_columns.append(
        change_column
    )


# ============================================================
# ADD ABSOLUTE FEATURE CHANGES
# ============================================================

absolute_change_columns = []

for feature in feature_columns:

    change_column = (
        f"{feature}_change"
    )

    absolute_column = (
        f"{feature}_abs_change"
    )

    changes[absolute_column] = (
        changes[change_column].abs()
    )

    absolute_change_columns.append(
        absolute_column
    )


# ============================================================
# MERGE INDIVIDUAL DETECTOR PROBABILITIES
# ============================================================

if individual_predictions is not None:

    print(
        "\nIndividual detector columns:"
    )

    print(
        individual_predictions.columns.tolist()
    )

    # Rename prediction ID to feature ID
    if prediction_id != id_column:

        individual_predictions = (
            individual_predictions.rename(
                columns={
                    prediction_id:
                        id_column
                }
            )
        )

    # Merge on original ID + humanization level
    merge_columns = [
        id_column,
        "humanization_level"
    ]

    available_prediction_columns = [
        column
        for column in individual_predictions.columns
        if column not in merge_columns
    ]

    prediction_subset = individual_predictions[
        merge_columns +
        available_prediction_columns
    ].copy()

    changes = pd.merge(
        changes,
        prediction_subset,
        on=merge_columns,
        how="left",
        suffixes=("", "_prediction")
    )


# ============================================================
# SAVE INDIVIDUAL CHANGE DATASET
# ============================================================

changes.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "\nSaved:",
    OUTPUT_FILE
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print(
    "\n========================================"
)

print(
    "INDIVIDUAL FEATURE-CHANGE ANALYSIS"
)

print(
    "========================================"
)


# We correlate each feature's change with
# actual edit percentage.

analysis_rows = []

for feature in feature_columns:

    change_column = (
        f"{feature}_change"
    )

    valid = changes[
        [
            change_column,
            "actual_edit_percentage"
        ]
    ].dropna()

    if len(valid) < 3:
        continue

    rho, p = spearmanr(
        valid[change_column],
        valid["actual_edit_percentage"]
    )

    analysis_rows.append({

        "feature":
            feature,

        "n":
            len(valid),

        "mean_change":
            valid[change_column].mean(),

        "median_change":
            valid[change_column].median(),

        "std_change":
            valid[change_column].std(),

        "spearman_vs_edit":
            rho,

        "p_value":
            p
    })


summary = pd.DataFrame(
    analysis_rows
)


# ============================================================
# FDR CORRECTION
# ============================================================

if len(summary) > 0:

    rejected, adjusted, _, _ = (
        multipletests(
            summary["p_value"],
            method="fdr_bh"
        )
    )

    summary[
        "p_adjusted"
    ] = adjusted

    summary[
        "significant_adjusted"
    ] = rejected


# ============================================================
# RANK BY FEATURE CHANGE
# ============================================================

summary[
    "correlation_strength"
] = summary[
    "spearman_vs_edit"
].abs()


summary = summary.sort_values(
    "correlation_strength",
    ascending=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\nTOP FEATURES CHANGING WITH "
    "HUMANIZATION"
)

print(
    summary[
        [
            "feature",
            "mean_change",
            "median_change",
            "spearman_vs_edit",
            "p_adjusted",
            "significant_adjusted"
        ]
    ]
    .head(20)
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.5f}"
    )
)


# ============================================================
# LEVEL-SPECIFIC FEATURE CHANGES
# ============================================================

level_rows = []

for level in sorted(
    changes["humanization_level"].unique()
):

    subset = changes[
        changes["humanization_level"] == level
    ]

    for feature in feature_columns:

        column = (
            f"{feature}_change"
        )

        level_rows.append({

            "humanization_level":
                level,

            "feature":
                feature,

            "mean_change":
                subset[column].mean(),

            "median_change":
                subset[column].median(),

            "std_change":
                subset[column].std()
        })


level_summary = pd.DataFrame(
    level_rows
)


# ============================================================
# SAVE STATISTICS
# ============================================================

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

level_file = (
    RESULTS_DIR /
    "phase7_feature_changes_by_level.csv"
)

level_summary.to_csv(
    level_file,
    index=False
)


print(
    "\nSaved:",
    SUMMARY_FILE
)

print(
    "Saved:",
    level_file
)


# ============================================================
# FINAL
# ============================================================

print(
    "\n========================================"
)

print(
    "PHASE 7 STEP 2 COMPLETE"
)

print(
    "========================================"
)

print(
    "\nIndividual feature trajectories have "
    "been created."
)

print(
    "These results are more informative than "
    "the six-point aggregate correlations."
)