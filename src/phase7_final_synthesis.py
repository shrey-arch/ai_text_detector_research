import pandas as pd
import numpy as np
from pathlib import Path

RESULTS = Path("results")

# ============================================================
# INPUT FILES
# ============================================================

PHASE5 = RESULTS / "disagreement_feature_tests.csv"
PHASE6 = RESULTS / "combined_humanization_results.csv"
PHASE7_FEATURES = RESULTS / "phase7_individual_feature_summary.csv"
PHASE7_DETECTORS = RESULTS / "phase7_cross_detector_feature_analysis.csv"
PHASE7_RHO = RESULTS / "phase7_cross_detector_rho_matrix.csv"

# ============================================================
# LOAD
# ============================================================

print("Loading Phase 5 results...")
phase5 = pd.read_csv(PHASE5)

print("Phase 5 rows:", len(phase5))

print("\nLoading Phase 6 results...")
phase6 = pd.read_csv(PHASE6)

print("Phase 6 rows:", len(phase6))

print("\nLoading Phase 7 feature results...")
phase7_features = pd.read_csv(PHASE7_FEATURES)

print("Phase 7 feature rows:", len(phase7_features))

print("\nLoading Phase 7 detector relationships...")
phase7_detectors = pd.read_csv(PHASE7_DETECTORS)

print("Phase 7 detector rows:", len(phase7_detectors))

print("\nLoading Phase 7 rho matrix...")
rho = pd.read_csv(PHASE7_RHO)

print("Rho matrix rows:", len(rho))


# ============================================================
# PHASE 5 FEATURE EXTRACTION
# ============================================================

print("\n========================================")
print("EXTRACTING PHASE 5 FEATURES")
print("========================================")

# Phase 5 comparison columns identify which group comparison
# produced the feature.

comparison_column = None

for col in [
    "comparison",
    "comparison_name",
    "group_comparison"
]:
    if col in phase5.columns:
        comparison_column = col
        break

if comparison_column is None:
    print(
        "WARNING: No comparison column found."
    )

    # Fall back to all unique feature names.
    phase5_features = set(
        phase5["feature"]
    )

else:

    phase5_features = set(
        phase5["feature"]
    )


print(
    "Unique Phase 5 features:",
    len(phase5_features)
)


# ============================================================
# PHASE 6 FEATURE-CHANGE FEATURES
# ============================================================

phase6_features = set(
    phase7_features[
        "feature"
    ]
)


print(
    "Unique humanization-changing features:",
    len(phase6_features)
)


# ============================================================
# PHASE 7 DETECTOR FEATURES
# ============================================================

phase7_detector_features = set(
    phase7_detectors[
        "feature"
    ]
)


print(
    "Unique detector-associated features:",
    len(phase7_detector_features)
)


# ============================================================
# FEATURE OVERLAP
# ============================================================

all_features = sorted(
    phase5_features |
    phase6_features |
    phase7_detector_features
)


overlap_rows = []

for feature in all_features:

    in_phase5 = (
        feature in phase5_features
    )

    in_phase6 = (
        feature in phase6_features
    )

    in_phase7 = (
        feature in phase7_detector_features
    )

    overlap_rows.append({

        "feature":
            feature,

        "phase5_disagreement":
            in_phase5,

        "phase6_humanization_change":
            in_phase6,

        "phase7_detector_relationship":
            in_phase7,

        "evidence_count":
            int(in_phase5) +
            int(in_phase6) +
            int(in_phase7)
    })


overlap = pd.DataFrame(
    overlap_rows
)


overlap = overlap.sort_values(
    [
        "evidence_count",
        "feature"
    ],
    ascending=[
        False,
        True
    ]
)


print(
    "\n========================================"
)

print(
    "FEATURE OVERLAP"
)

print(
    "========================================"
)

print(
    overlap[
        overlap[
            "evidence_count"
        ] >= 2
    ].to_string(
        index=False
    )
)


# ============================================================
# STRONG THREE-STAGE FEATURES
# ============================================================

three_stage = overlap[
    overlap[
        "evidence_count"
    ] == 3
].copy()


print(
    "\n========================================"
)

print(
    "THREE-STAGE FEATURES"
)

print(
    "========================================"
)

if len(three_stage) > 0:

    print(
        three_stage[
            [
                "feature",
                "evidence_count"
            ]
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No features were found in all three "
        "analysis stages."
    )


# ============================================================
# PHASE 6 DETECTION COLLAPSE
# ============================================================

print(
    "\n========================================"
)

print(
    "DETECTION COLLAPSE SUMMARY"
)

print(
    "========================================"
)

collapse_rows = []

for detector in [
    "linguistic_ai_detection_rate",
    "lr_ai_detection_rate",
    "svm_ai_detection_rate"
]:

    below = phase6[
        phase6[
            detector
        ] < 0.50
    ]

    if len(below) > 0:

        first = below.iloc[0]

        collapse_rows.append({

            "detector":
                detector,

            "first_level_below_50":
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


collapse = pd.DataFrame(
    collapse_rows
)

print(
    collapse.to_string(
        index=False
    )
)


# ============================================================
# DETECTOR-SPECIFIC TOP FEATURES
# ============================================================

print(
    "\n========================================"
)

print(
    "DETECTOR-SPECIFIC FEATURE SUMMARY"
)

print(
    "========================================"
)

for detector in [
    "linguistic",
    "tfidf_lr",
    "tfidf_svm"
]:

    subset = phase7_detectors[
        phase7_detectors[
            "detector"
        ] == detector
    ].copy()

    subset = subset.sort_values(
        "mean_absolute_rho",
        ascending=False
    )

    print(
        f"\n{detector.upper()}"
    )

    print(
        subset[
            [
                "feature",
                "mean_rho",
                "mean_absolute_rho",
                "direction_consistency",
                "significant_after_fdr"
            ]
        ]
        .head(10)
        .to_string(
            index=False
        )
    )


# ============================================================
# FEATURE CHANGE MAGNITUDE
# ============================================================

print(
    "\n========================================"
)

print(
    "LARGEST HUMANIZATION FEATURE CHANGES"
)

print(
    "========================================"
)

change_features = phase7_features.copy()

if "mean_change" in change_features.columns:

    change_features[
        "absolute_mean_change"
    ] = change_features[
        "mean_change"
    ].abs()

    print(
        change_features.sort_values(
            "absolute_mean_change",
            ascending=False
        )[
            [
                "feature",
                "mean_change",
                "median_change",
                "spearman_vs_edit",
                "significant_adjusted"
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )


# ============================================================
# CENTRAL RESEARCH TABLE
# ============================================================

print(
    "\n========================================"
)

print(
    "CENTRAL RESEARCH EVIDENCE TABLE"
)

print(
    "========================================"
)

central = overlap.copy()


# Add humanization change statistics

change_lookup = (
    phase7_features[
        [
            "feature",
            "mean_change",
            "median_change",
            "spearman_vs_edit"
        ]
    ]
    .drop_duplicates(
        "feature"
    )
)

central = central.merge(
    change_lookup,
    on="feature",
    how="left"
)


# Add detector relationships

for detector in [
    "linguistic",
    "tfidf_lr",
    "tfidf_svm"
]:

    detector_subset = (
        phase7_detectors[
            phase7_detectors[
                "detector"
            ] == detector
        ][
            [
                "feature",
                "mean_rho",
                "significant_after_fdr"
            ]
        ]
        .rename(
            columns={
                "mean_rho":
                    f"{detector}_rho",

                "significant_after_fdr":
                    f"{detector}_significant"
            }
        )
    )

    central = central.merge(
        detector_subset,
        on="feature",
        how="left"
    )


central = central.sort_values(
    [
        "evidence_count",
        "feature"
    ],
    ascending=[
        False,
        True
    ]
)


print(
    central[
        [
            "feature",
            "phase5_disagreement",
            "phase6_humanization_change",
            "phase7_detector_relationship",
            "mean_change",
            "spearman_vs_edit",
            "linguistic_rho",
            "tfidf_lr_rho",
            "tfidf_svm_rho"
        ]
    ]
    .head(30)
    .to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

overlap_file = (
    RESULTS /
    "phase7_final_feature_overlap.csv"
)

collapse_file = (
    RESULTS /
    "phase7_final_detection_collapse.csv"
)

central_file = (
    RESULTS /
    "phase7_final_research_evidence.csv"
)


overlap.to_csv(
    overlap_file,
    index=False
)

collapse.to_csv(
    collapse_file,
    index=False
)

central.to_csv(
    central_file,
    index=False
)


print(
    "\n========================================"
)

print(
    "PHASE 7 FINAL SYNTHESIS STEP 1 COMPLETE"
)

print(
    "========================================"
)

print(
    "Saved:"
)

print(
    overlap_file
)

print(
    collapse_file
)

print(
    central_file
)