import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = Path("results")

INPUT_FILE = (
    RESULTS_DIR /
    "phase8_collapse_stability.csv"
)


# ============================================================
# LOAD
# ============================================================

print("Loading collapse stability results...")

df = pd.read_csv(INPUT_FILE)

print(
    "Rows:",
    len(df)
)


# ============================================================
# CLEAN
# ============================================================

df = df.dropna(
    subset=[
        "collapse_actual_edit_percentage"
    ]
)


# ============================================================
# SUMMARY BY DETECTOR
# ============================================================

summary = (
    df
    .groupby("detector")
    .agg(
        seeds=(
            "seed",
            "count"
        ),

        mean_collapse_edit=(
            "collapse_actual_edit_percentage",
            "mean"
        ),

        median_collapse_edit=(
            "collapse_actual_edit_percentage",
            "median"
        ),

        std_collapse_edit=(
            "collapse_actual_edit_percentage",
            "std"
        ),

        min_collapse_edit=(
            "collapse_actual_edit_percentage",
            "min"
        ),

        max_collapse_edit=(
            "collapse_actual_edit_percentage",
            "max"
        )
    )
    .reset_index()
)


# ============================================================
# COUNT COLLAPSE LEVELS
# ============================================================

level_counts = (
    df
    .groupby(
        [
            "detector",
            "collapse_requested_level"
        ]
    )
    .size()
    .reset_index(
        name="seed_count"
    )
)


# ============================================================
# COLLAPSE PROPORTIONS
# ============================================================

level_counts[
    "proportion_of_seeds"
] = (
    level_counts["seed_count"]
    /
    level_counts.groupby(
        "detector"
    )["seed_count"]
    .transform("sum")
)


# ============================================================
# MOST COMMON COLLAPSE LEVEL
# ============================================================

modal_rows = []

for detector, group in level_counts.groupby(
    "detector"
):

    row = group.loc[
        group["seed_count"].idxmax()
    ]

    modal_rows.append({

        "detector":
            detector,

        "modal_collapse_level":
            row[
                "collapse_requested_level"
            ],

        "modal_seed_count":
            row[
                "seed_count"
            ],

        "modal_proportion":
            row[
                "proportion_of_seeds"
            ]
    })


modal = pd.DataFrame(
    modal_rows
)


# ============================================================
# COMBINE SUMMARY
# ============================================================

final_summary = summary.merge(
    modal,
    on="detector",
    how="left"
)


# ============================================================
# PRINT
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 2 — COLLAPSE STABILITY")
print("========================================")

print("\nCOLLAPSE SUMMARY")

print(
    final_summary.to_string(
        index=False
    )
)


print("\n========================================")
print("COLLAPSE LEVEL FREQUENCY")
print("========================================")

print(
    level_counts.to_string(
        index=False
    )
)


# ============================================================
# INTERPRETATION
# ============================================================

print("\n========================================")
print("ROBUSTNESS INTERPRETATION")
print("========================================")

for _, row in final_summary.iterrows():

    detector = row["detector"]

    mean_level = (
        row["mean_collapse_edit"]
    )

    std_level = (
        row["std_collapse_edit"]
    )

    modal_level = (
        row["modal_collapse_level"]
    )

    modal_prop = (
        row["modal_proportion"]
    )

    print(
        f"\n{detector}"
    )

    print(
        f"Mean collapse level: "
        f"{mean_level:.2f}%"
    )

    print(
        f"Std deviation: "
        f"{std_level:.2f}%"
    )

    print(
        f"Most common measured level: "
        f"{modal_level:.2f}%"
    )

    print(
        f"Seeds at modal level: "
        f"{modal_prop:.1%}"
    )


# ============================================================
# SAVE
# ============================================================

summary_file = (
    RESULTS_DIR /
    "phase8_collapse_stability_summary.csv"
)

levels_file = (
    RESULTS_DIR /
    "phase8_collapse_level_frequency.csv"
)


final_summary.to_csv(
    summary_file,
    index=False
)

level_counts.to_csv(
    levels_file,
    index=False
)


print("\n========================================")
print("PHASE 8 STEP 2 COMPLETE")
print("========================================")

print(
    "Saved:",
    summary_file
)

print(
    "Saved:",
    levels_file
)