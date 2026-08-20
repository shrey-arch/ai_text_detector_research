import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, pearsonr


RESULTS_DIR = Path("results")

FEATURE_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_results.csv"
)

DETECTION_FILE = (
    RESULTS_DIR /
    "combined_humanization_results.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "phase7_feature_detection_correlations.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading Phase 6 results...")

features = pd.read_csv(FEATURE_FILE)
detection = pd.read_csv(DETECTION_FILE)

print(
    "Feature rows:",
    len(features)
)

print(
    "Detection rows:",
    len(detection)
)


# ============================================================
# AGGREGATE LINGUISTIC FEATURES
# ============================================================

metadata = [
    "original_id",
    "humanization_level",
    "actual_edit_percentage"
]

feature_columns = [
    column
    for column in features.columns
    if column not in metadata
]

feature_means = (
    features
    .groupby(
        "humanization_level"
    )[feature_columns]
    .mean()
    .reset_index()
)


# ============================================================
# MERGE WITH DETECTION RESULTS
# ============================================================

analysis = pd.merge(
    feature_means,
    detection[
        [
            "requested_level",
            "actual_edit_percentage",
            "linguistic_ai_detection_rate",
            "lr_ai_detection_rate",
            "svm_ai_detection_rate",
            "mean_detector_detection"
        ]
    ],
    left_on="humanization_level",
    right_on="requested_level",
    how="inner"
)


print(
    "\nMerged analysis rows:",
    len(analysis)
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

detectors = {

    "linguistic":
        "linguistic_ai_detection_rate",

    "tfidf_lr":
        "lr_ai_detection_rate",

    "tfidf_svm":
        "svm_ai_detection_rate",

    "mean_detector":
        "mean_detector_detection"
}


results = []


for feature in feature_columns:

    values = analysis[feature]

    # --------------------------------------------------------
    # Feature vs modification
    # --------------------------------------------------------

    edit_values = (
        analysis[
            "actual_edit_percentage"
        ]
    )

    spearman_edit, p_edit = spearmanr(
        values,
        edit_values
    )

    pearson_edit, _ = pearsonr(
        values,
        edit_values
    )


    # --------------------------------------------------------
    # Feature vs detector detection
    # --------------------------------------------------------

    row = {

        "feature":
            feature,

        "spearman_vs_edit":
            spearman_edit,

        "p_vs_edit":
            p_edit,

        "pearson_vs_edit":
            pearson_edit
    }


    for detector_name, column in detectors.items():

        spearman_detection, p_detection = (
            spearmanr(
                values,
                analysis[column]
            )
        )

        pearson_detection, _ = pearsonr(
            values,
            analysis[column]
        )

        row[
            f"spearman_vs_{detector_name}"
        ] = spearman_detection

        row[
            f"p_vs_{detector_name}"
        ] = p_detection

        row[
            f"pearson_vs_{detector_name}"
        ] = pearson_detection


    results.append(row)


correlations = pd.DataFrame(
    results
)


# ============================================================
# MULTIPLE-TEST CORRECTION
# ============================================================

# Benjamini-Hochberg FDR correction.

from statsmodels.stats.multitest import multipletests


for detector_name in detectors:

    p_column = (
        f"p_vs_{detector_name}"
    )

    adjusted_column = (
        f"p_adjusted_vs_{detector_name}"
    )

    rejected, adjusted, _, _ = (
        multipletests(
            correlations[p_column],
            method="fdr_bh"
        )
    )

    correlations[
        adjusted_column
    ] = adjusted


# ============================================================
# FEATURE CHANGE MAGNITUDE
# ============================================================

baseline = analysis[
    analysis["humanization_level"] == 0
].iloc[0]

maximum = analysis.iloc[-1]


change_rows = []

for feature in feature_columns:

    baseline_value = baseline[
        feature
    ]

    maximum_value = maximum[
        feature
    ]

    absolute_change = (
        maximum_value -
        baseline_value
    )

    relative_change = (
        absolute_change /
        abs(baseline_value)
        if baseline_value != 0
        else np.nan
    )

    change_rows.append({

        "feature":
            feature,

        "baseline_value":
            baseline_value,

        "maximum_edit_value":
            maximum_value,

        "absolute_change":
            absolute_change,

        "relative_change":
            relative_change,

        "absolute_change_magnitude":
            abs(absolute_change)
    })


changes = pd.DataFrame(
    change_rows
)


# ============================================================
# MERGE RESULTS
# ============================================================

final = pd.merge(
    changes,
    correlations,
    on="feature"
)


# ============================================================
# RANK FEATURES
# ============================================================

# Primary ranking:
# absolute Spearman correlation with mean detector detection.

final[
    "mean_detector_correlation_strength"
] = final[
    "spearman_vs_mean_detector"
].abs()


final = final.sort_values(
    "mean_detector_correlation_strength",
    ascending=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n========================================")
print("PHASE 7 FEATURE-DETECTION ANALYSIS")
print("========================================")

print(
    "\nTop features associated with "
    "mean detector detection:"
)

display_columns = [
    "feature",
    "absolute_change",
    "relative_change",
    "spearman_vs_edit",
    "spearman_vs_mean_detector",
    "p_adjusted_vs_mean_detector"
]

print(
    final[
        display_columns
    ]
    .head(20)
    .to_string(
        index=False,
        float_format=lambda x:
        f"{x:.5f}"
    )
)


# ============================================================
# TOP FEATURES BY EDIT CORRELATION
# ============================================================

print(
    "\n========================================"
)

print(
    "TOP FEATURES CHANGING WITH MODIFICATION"
)

print(
    "========================================"
)

edit_ranked = final.sort_values(
    "spearman_vs_edit",
    key=lambda x: x.abs(),
    ascending=False
)

print(
    edit_ranked[
        [
            "feature",
            "absolute_change",
            "relative_change",
            "spearman_vs_edit",
            "p_vs_edit"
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
# SAVE
# ============================================================

final.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "\nSaved:",
    OUTPUT_FILE
)

print(
    "\nPhase 7 Step 1 complete."
)