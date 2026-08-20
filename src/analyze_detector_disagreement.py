import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix

RESULTS_DIR = Path("results")

INPUT_PATH = RESULTS_DIR / "detector_predictions.csv"

print("Loading prediction matrix...")

df = pd.read_csv(INPUT_PATH)

print("Rows:", len(df))


# ============================================================
# BASIC DISAGREEMENT BY CLASS
# ============================================================

print("\n========================================")
print("DISAGREEMENT BY ACTUAL CLASS")
print("========================================")

for source in ["human", "ai"]:

    subset = df[df["source"] == source]

    total = len(subset)

    disagreements = (
        subset["agreement"] == "disagreement"
    ).sum()

    unanimous = total - disagreements

    print(f"\n{source.upper()}")

    print("Total:", total)

    print(
        "Unanimous:",
        unanimous,
        f"({unanimous / total * 100:.2f}%)"
    )

    print(
        "Disagreement:",
        disagreements,
        f"({disagreements / total * 100:.2f}%)"
    )


# ============================================================
# PAIRWISE DISAGREEMENT
# ============================================================

detectors = {
    "Linguistic": "linguistic_prediction",
    "TFIDF_LR": "tfidf_lr_prediction",
    "TFIDF_SVM": "tfidf_svm_prediction"
}

print("\n========================================")
print("PAIRWISE DISAGREEMENT")
print("========================================")

pair_results = []

names = list(detectors.keys())

for i in range(len(names)):

    for j in range(i + 1, len(names)):

        name_a = names[i]
        name_b = names[j]

        col_a = detectors[name_a]
        col_b = detectors[name_b]

        disagreement = (
            df[col_a] != df[col_b]
        )

        count = disagreement.sum()

        percentage = (
            count / len(df) * 100
        )

        print(
            f"{name_a} vs {name_b}: "
            f"{count} ({percentage:.2f}%)"
        )

        pair_results.append({

            "detector_a": name_a,
            "detector_b": name_b,
            "disagreements": count,
            "percentage": percentage
        })


pair_df = pd.DataFrame(
    pair_results
)


# ============================================================
# PAIRWISE DISAGREEMENT BY CLASS
# ============================================================

print("\n========================================")
print("PAIRWISE DISAGREEMENT BY CLASS")
print("========================================")

class_pair_results = []

for i in range(len(names)):

    for j in range(i + 1, len(names)):

        name_a = names[i]
        name_b = names[j]

        col_a = detectors[name_a]
        col_b = detectors[name_b]

        for source in ["human", "ai"]:

            subset = df[
                df["source"] == source
            ]

            disagreement = (
                subset[col_a] !=
                subset[col_b]
            )

            count = disagreement.sum()

            percentage = (
                count /
                len(subset) *
                100
            )

            print(
                f"{name_a} vs {name_b} | "
                f"{source}: "
                f"{count} ({percentage:.2f}%)"
            )

            class_pair_results.append({

                "detector_a": name_a,
                "detector_b": name_b,
                "source": source,
                "disagreements": count,
                "percentage": percentage
            })


class_pair_df = pd.DataFrame(
    class_pair_results
)


# ============================================================
# DISAGREEMENT PATTERNS
# ============================================================

print("\n========================================")
print("DISAGREEMENT PATTERNS BY ACTUAL CLASS")
print("========================================")

pattern_table = (
    pd.crosstab(
        df["prediction_pattern"],
        df["source"]
    )
)

print(pattern_table)


# ============================================================
# ERROR TYPE
# ============================================================

print("\n========================================")
print("ERROR TYPES")
print("========================================")

# label = 1 means AI
# label = 0 means Human

df["majority_prediction"] = (
    df[
        [
            "linguistic_prediction",
            "tfidf_lr_prediction",
            "tfidf_svm_prediction"
        ]
    ]
    .sum(axis=1)
    >= 2
)

df["majority_prediction"] = (
    df["majority_prediction"]
    .astype(int)
)


df["error_type"] = "correct"

df.loc[
    (df["actual"] == 1) &
    (df["majority_prediction"] == 0),
    "error_type"
] = "AI_false_negative"

df.loc[
    (df["actual"] == 0) &
    (df["majority_prediction"] == 1),
    "error_type"
] = "Human_false_positive"


print(
    df["error_type"]
    .value_counts()
)


# ============================================================
# DISAGREEMENT + ERROR
# ============================================================

print("\n========================================")
print("DISAGREEMENT + ERROR")
print("========================================")

disagreement_df = df[
    df["agreement"] == "disagreement"
]

print(
    "Total disagreement:",
    len(disagreement_df)
)

print(
    "\nError type within disagreement cases:"
)

print(
    disagreement_df[
        "error_type"
    ].value_counts()
)


# ============================================================
# DETECTOR INDIVIDUAL PERFORMANCE
# ============================================================

print("\n========================================")
print("INDIVIDUAL DETECTOR PERFORMANCE")
print("========================================")

performance_rows = []

for name, column in detectors.items():

    accuracy = (
        df[column] ==
        df["actual"]
    ).mean()

    performance_rows.append({

        "detector": name,

        "accuracy": accuracy,

        "correct": (
            df[column] ==
            df["actual"]
        ).sum(),

        "incorrect": (
            df[column] !=
            df["actual"]
        ).sum()
    })

    print(
        f"{name}: "
        f"{accuracy * 100:.2f}%"
    )


performance_df = pd.DataFrame(
    performance_rows
)


# ============================================================
# CONFUSION MATRICES
# ============================================================

print("\n========================================")
print("CONFUSION MATRICES")
print("========================================")

for name, column in detectors.items():

    cm = confusion_matrix(
        df["actual"],
        df[column]
    )

    print(f"\n{name}")

    print(cm)


# ============================================================
# SAVE RESULTS
# ============================================================

pair_df.to_csv(
    RESULTS_DIR /
    "pairwise_disagreement.csv",
    index=False
)

class_pair_df.to_csv(
    RESULTS_DIR /
    "pairwise_disagreement_by_class.csv",
    index=False
)

pattern_table.to_csv(
    RESULTS_DIR /
    "disagreement_patterns_by_class.csv"
)

performance_df.to_csv(
    RESULTS_DIR /
    "detector_performance_from_matrix.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR /
    "detector_predictions_analyzed.csv",
    index=False
)

print("\n========================================")
print("SAVED")
print("========================================")

print(
    "results/pairwise_disagreement.csv"
)

print(
    "results/pairwise_disagreement_by_class.csv"
)

print(
    "results/disagreement_patterns_by_class.csv"
)

print(
    "results/detector_performance_from_matrix.csv"
)

print(
    "results/detector_predictions_analyzed.csv"
)