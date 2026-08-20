import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import spearmanr


# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = Path("results")

HUMANIZATION_FILE = (
    RESULTS_DIR /
    "combined_humanization_results.csv"
)

FEATURE_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_changes.csv"
)


# ============================================================
# LOAD
# ============================================================

print("Loading Phase 6/7 results...")

humanization = pd.read_csv(
    HUMANIZATION_FILE
)

features = pd.read_csv(
    FEATURE_FILE
)

print(
    "Humanization rows:",
    len(humanization)
)

print(
    "Feature rows:",
    len(features)
)


# ============================================================
# PART 1 — ALTERNATIVE DETECTION THRESHOLDS
# ============================================================

print("\n========================================")
print("ALTERNATIVE COLLAPSE THRESHOLDS")
print("========================================")

thresholds = [
    0.60,
    0.55,
    0.50,
    0.45,
    0.40
]

detectors = [
    "linguistic_ai_detection_rate",
    "lr_ai_detection_rate",
    "svm_ai_detection_rate"
]

threshold_results = []


for detector in detectors:

    detector_name = detector.replace(
        "_ai_detection_rate",
        ""
    )

    for threshold in thresholds:

        ordered = humanization.sort_values(
            "actual_edit_percentage"
        )

        below = ordered[
            ordered[detector] < threshold
        ]

        if len(below) > 0:

            first = below.iloc[0]

            threshold_results.append({

                "detector":
                    detector_name,

                "threshold":
                    threshold,

                "collapse_level":
                    first[
                        "requested_level"
                    ],

                "actual_edit_percentage":
                    first[
                        "actual_edit_percentage"
                    ],

                "detection_rate":
                    first[
                        detector
                    ]
            })

        else:

            threshold_results.append({

                "detector":
                    detector_name,

                "threshold":
                    threshold,

                "collapse_level":
                    np.nan,

                "actual_edit_percentage":
                    np.nan,

                "detection_rate":
                    np.nan
            })


threshold_df = pd.DataFrame(
    threshold_results
)

print(
    threshold_df.to_string(
        index=False
    )
)


# ============================================================
# PART 2 — CORRELATION ROBUSTNESS
# ============================================================

print("\n========================================")
print("FEATURE / EDIT-LEVEL CORRELATION")
print("========================================")


feature_columns = [
    c
    for c in features.columns
    if (
        c.endswith("_change")
        and not c.endswith("_abs_change")
    )
]

correlation_rows = []


for feature in feature_columns:

    x = features[
        "actual_edit_percentage"
    ]

    y = features[
        feature
    ]

    valid = (
        x.notna()
        &
        y.notna()
    )

    if valid.sum() < 3:
        continue

    rho, p = spearmanr(
        x[valid],
        y[valid]
    )

    correlation_rows.append({

        "feature":
            feature.replace(
                "_change",
                ""
            ),

        "spearman_rho":
            rho,

        "absolute_rho":
            abs(rho),

        "p_value":
            p,

        "n":
            valid.sum()
    })


correlations = pd.DataFrame(
    correlation_rows
)

correlations = correlations.sort_values(
    "absolute_rho",
    ascending=False
)

print(
    correlations.head(
        20
    ).to_string(
        index=False
    )
)


# ============================================================
# PART 3 — DIRECTION STABILITY ACROSS LEVELS
# ============================================================

print("\n========================================")
print("DIRECTION STABILITY")
print("========================================")


levels = sorted(
    features[
        "humanization_level"
    ].unique()
)

direction_rows = []


for feature in feature_columns:

    feature_name = feature.replace(
        "_change",
        ""
    )

    rhos = []

    for level in levels:

        subset = features[
            features[
                "humanization_level"
            ] == level
        ]

        x = subset[
            "actual_edit_percentage"
        ]

        y = subset[
            feature
        ]

        valid = (
            x.notna()
            &
            y.notna()
        )

        if valid.sum() < 3:
            continue

        rho, _ = spearmanr(
            x[valid],
            y[valid]
        )

        rhos.append(rho)

    if len(rhos) == 0:
        continue

    positive = sum(
        r > 0
        for r in rhos
    )

    negative = sum(
        r < 0
        for r in rhos
    )

    direction_rows.append({

        "feature":
            feature_name,

        "levels_tested":
            len(rhos),

        "positive_levels":
            positive,

        "negative_levels":
            negative,

        "direction_consistency":
            max(
                positive,
                negative
            )
            /
            len(rhos),

        "mean_level_rho":
            np.mean(rhos),

        "mean_absolute_level_rho":
            np.mean(
                np.abs(rhos)
            )
    })


direction = pd.DataFrame(
    direction_rows
)

direction = direction.sort_values(
    [
        "direction_consistency",
        "mean_absolute_level_rho"
    ],
    ascending=False
)

print(
    direction.head(
        20
    ).to_string(
        index=False
    )
)


# ============================================================
# PART 4 — FEATURE RANKING STABILITY
# ============================================================

print("\n========================================")
print("CROSS-SEED FEATURE STABILITY")
print("========================================")

ranking_file = (
    RESULTS_DIR /
    "phase8_feature_ranking_stability.csv"
)

if ranking_file.exists():

    ranking = pd.read_csv(
        ranking_file
    )

    stable = ranking.sort_values(
        [
            "presence_rate",
            "mean_rank"
        ],
        ascending=[
            False,
            True
        ]
    )

    print(
        stable.head(
            15
        ).to_string(
            index=False
        )
    )

else:

    print(
        "Feature-ranking stability file not found."
    )


# ============================================================
# PART 5 — SUMMARY OF SENSITIVITY
# ============================================================

print("\n========================================")
print("SENSITIVITY SUMMARY")
print("========================================")


summary_rows = []


for detector in (
    threshold_df[
        "detector"
    ].unique()
):

    subset = threshold_df[
        threshold_df[
            "detector"
        ] == detector
    ].dropna(
        subset=[
            "actual_edit_percentage"
        ]
    )

    if len(subset) > 0:

        summary_rows.append({

            "detector":
                detector,

            "thresholds_tested":
                len(subset),

            "min_collapse_edit":
                subset[
                    "actual_edit_percentage"
                ].min(),

            "max_collapse_edit":
                subset[
                    "actual_edit_percentage"
                ].max(),

            "mean_collapse_edit":
                subset[
                    "actual_edit_percentage"
                ].mean(),

            "collapse_range":
                (
                    subset[
                        "actual_edit_percentage"
                    ].max()
                    -
                    subset[
                        "actual_edit_percentage"
                    ].min()
                )
        })


sensitivity_summary = pd.DataFrame(
    summary_rows
)

print(
    sensitivity_summary.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

threshold_file = (
    RESULTS_DIR /
    "phase8_threshold_sensitivity.csv"
)

correlation_file = (
    RESULTS_DIR /
    "phase8_correlation_sensitivity.csv"
)

direction_file = (
    RESULTS_DIR /
    "phase8_direction_stability.csv"
)

summary_file = (
    RESULTS_DIR /
    "phase8_sensitivity_summary.csv"
)


threshold_df.to_csv(
    threshold_file,
    index=False
)

correlations.to_csv(
    correlation_file,
    index=False
)

direction.to_csv(
    direction_file,
    index=False
)

sensitivity_summary.to_csv(
    summary_file,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 4 COMPLETE")
print("========================================")

print(
    "Saved:",
    threshold_file
)

print(
    "Saved:",
    correlation_file
)

print(
    "Saved:",
    direction_file
)

print(
    "Saved:",
    summary_file
)