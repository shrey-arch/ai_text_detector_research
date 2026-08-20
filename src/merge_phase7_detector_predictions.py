import pandas as pd
from pathlib import Path

RESULTS = Path("results")

FEATURE_FILE = (
    RESULTS / "phase7_individual_feature_changes.csv"
)

DETECTOR_FILE = (
    RESULTS / "humanization_detector_individual_predictions.csv"
)

OUTPUT_FILE = (
    RESULTS / "phase7_cross_detector_dataset.csv"
)


print("Loading Phase 7 feature data...")

features = pd.read_csv(
    FEATURE_FILE
)

print(
    "Feature rows:",
    len(features)
)


print("\nLoading detector predictions...")

detectors = pd.read_csv(
    DETECTOR_FILE
)

print(
    "Detector rows:",
    len(detectors)
)


# Keep only detector information needed
detector_columns = [
    "original_id",
    "humanization_level",
    "actual_edit_percentage",
    "lr_prediction",
    "lr_ai_probability",
    "svm_prediction",
    "svm_ai_probability"
]

detectors = detectors[
    detector_columns
]


# ------------------------------------------------------------
# MERGE
# ------------------------------------------------------------

print("\nMerging...")

merged = features.merge(
    detectors,
    on=[
        "original_id",
        "humanization_level",
        "actual_edit_percentage"
    ],
    how="inner"
)


print(
    "Merged rows:",
    len(merged)
)


# ------------------------------------------------------------
# CHECK
# ------------------------------------------------------------

print("\nDetector columns:")

print(
    [
        column
        for column in merged.columns
        if "probability" in column
        or "prediction" in column
    ]
)


print("\nRows by humanization level:")

print(
    merged[
        "humanization_level"
    ].value_counts().sort_index()
)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

merged.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "\nSaved:",
    OUTPUT_FILE
)

print(
    "\nPhase 7 cross-detector dataset created."
)