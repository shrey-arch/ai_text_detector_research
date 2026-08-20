import pandas as pd
from pathlib import Path


RESULTS_DIR = Path("results")


# ============================================================
# LOAD RESULTS
# ============================================================

print("Loading humanization detector results...")

tfidf = pd.read_csv(
    RESULTS_DIR / "humanization_detector_results.csv"
)

ling = pd.read_csv(
    RESULTS_DIR / "humanization_linguistic_detector_results.csv"
)


# ============================================================
# SELECT REQUIRED COLUMNS
# ============================================================

tfidf = tfidf[
    [
        "requested_level",
        "actual_edit_percentage",
        "lr_ai_detection_rate",
        "svm_ai_detection_rate"
    ]
].copy()


ling = ling[
    [
        "humanization_level",
        "actual_edit_percentage",
        "ai_detection_rate"
    ]
].copy()


ling = ling.rename(
    columns={
        "humanization_level":
            "requested_level",

        "ai_detection_rate":
            "linguistic_ai_detection_rate"
    }
)


# ============================================================
# MERGE
# ============================================================

results = pd.merge(
    tfidf,
    ling[
        [
            "requested_level",
            "linguistic_ai_detection_rate"
        ]
    ],
    on="requested_level",
    how="inner"
)


# ============================================================
# DETECTOR ORDER
# ============================================================

detectors = [
    "linguistic_ai_detection_rate",
    "lr_ai_detection_rate",
    "svm_ai_detection_rate"
]


# ============================================================
# DETECTION LOSS
# ============================================================

for detector in detectors:

    baseline = results.loc[
        results["requested_level"] == 0,
        detector
    ].iloc[0]

    results[
        detector.replace(
            "_ai_detection_rate",
            "_absolute_loss"
        )
    ] = (
        baseline -
        results[detector]
    )

    results[
        detector.replace(
            "_ai_detection_rate",
            "_relative_detection_remaining"
        )
    ] = (
        results[detector] /
        baseline
    )


# ============================================================
# MEAN DETECTION
# ============================================================

results["mean_detector_detection"] = (
    results[detectors].mean(axis=1)
)


# ============================================================
# DETECTOR DISAGREEMENT
# ============================================================

# Range between strongest and weakest detector.

results["detector_detection_range"] = (
    results[detectors].max(axis=1)
    -
    results[detectors].min(axis=1)
)


# Standard deviation across detectors.

results["detector_detection_std"] = (
    results[detectors].std(axis=1)
)


# ============================================================
# NUMBER OF DETECTORS ABOVE 50%
# ============================================================

results["detectors_above_50pct"] = (
    results[detectors]
    .ge(0.50)
    .sum(axis=1)
)


# ============================================================
# COLLAPSE POINTS
# ============================================================

print("\n========================================")
print("DETECTION COLLAPSE ANALYSIS")
print("========================================")


for detector in detectors:

    collapsed = results[
        results[detector] < 0.50
    ]

    if len(collapsed) > 0:

        first = collapsed.iloc[0]

        print(
            f"\n{detector}"
        )

        print(
            "First point below 50%:"
        )

        print(
            f"  Requested level: "
            f"{first['requested_level']:.2f}"
        )

        print(
            f"  Actual edit: "
            f"{first['actual_edit_percentage']:.2f}%"
        )

        print(
            f"  Detection rate: "
            f"{first[detector] * 100:.2f}%"
        )

    else:

        print(
            f"\n{detector}: "
            "never dropped below 50%"
        )


# ============================================================
# PRINT MAIN TABLE
# ============================================================

print("\n========================================")
print("COMBINED HUMANIZATION RESULTS")
print("========================================")

display_columns = [
    "requested_level",
    "actual_edit_percentage",
    "linguistic_ai_detection_rate",
    "lr_ai_detection_rate",
    "svm_ai_detection_rate",
    "mean_detector_detection",
    "detector_detection_range",
    "detectors_above_50pct"
]

print(
    results[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x:
        f"{x:.4f}"
    )
)


# ============================================================
# SAVE MASTER TABLE
# ============================================================

output_file = (
    RESULTS_DIR /
    "combined_humanization_results.csv"
)

results.to_csv(
    output_file,
    index=False
)

print(
    "\nSaved:",
    output_file
)


# ============================================================
# SAVE COLLAPSE SUMMARY
# ============================================================

collapse_rows = []

for detector in detectors:

    collapsed = results[
        results[detector] < 0.50
    ]

    if len(collapsed) > 0:

        row = collapsed.iloc[0]

        collapse_rows.append({

            "detector":
                detector,

            "collapse_definition":
                "first measured point below 50% AI detection",

            "requested_level":
                row["requested_level"],

            "actual_edit_percentage":
                row["actual_edit_percentage"],

            "detection_rate":
                row[detector]
        })

    else:

        collapse_rows.append({

            "detector":
                detector,

            "collapse_definition":
                "not observed",

            "requested_level":
                None,

            "actual_edit_percentage":
                None,

            "detection_rate":
                None
        })


collapse_df = pd.DataFrame(
    collapse_rows
)

collapse_file = (
    RESULTS_DIR /
    "humanization_collapse_summary.csv"
)

collapse_df.to_csv(
    collapse_file,
    index=False
)

print(
    "Saved:",
    collapse_file
)


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n========================================")
print("PHASE 6 STEP 4 COMPLETE")
print("========================================")

print(
    "\nImportant:"
)

print(
    "Collapse point here means the first "
    "MEASURED edit level below 50% detection."
)

print(
    "It is NOT yet an interpolated exact "
    "threshold."
)