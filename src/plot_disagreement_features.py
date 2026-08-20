import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("results")

tests = pd.read_csv(
    RESULTS / "disagreement_feature_tests.csv"
)

summary = pd.read_csv(
    RESULTS / "disagreement_group_feature_summary.csv"
)


# ============================================================
# 1. TOP EFFECT SIZES
# ============================================================

comparisons = tests["comparison"].unique()

for comparison in comparisons:

    df = tests[
        tests["comparison"] == comparison
    ].copy()

    df["abs_effect"] = df["effect_size"].abs()

    df = (
        df.sort_values(
            "abs_effect",
            ascending=False
        )
        .head(10)
        .sort_values("abs_effect")
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        df["feature"],
        df["effect_size"]
    )

    plt.xlabel("Effect size")
    plt.ylabel("Feature")
    plt.title(
        "Top linguistic differences: "
        + comparison.replace("_", " ")
    )

    plt.tight_layout()

    filename = (
        comparison.lower()
        + "_effect_sizes.png"
    )

    plt.savefig(
        RESULTS / filename,
        dpi=300
    )

    plt.close()

    print(
        "Saved:",
        RESULTS / filename
    )


# ============================================================
# 2. SELECT IMPORTANT FEATURES
# ============================================================

important_features = [
    "type_token_ratio",
    "repetition_ratio",
    "stopword_ratio",
    "avg_word_length",
    "avg_dependency_depth",
    "root_ratio",
    "word_length_std",
    "auxiliary_ratio"
]


# ============================================================
# 3. GROUP COMPARISON
# ============================================================

group_order = [
    "AI_all_correct",
    "AI_disagreement_correct",
    "AI_detection_failure",
    "Human_all_correct",
    "Human_disagreement_correct",
    "Human_detection_failure"
]


for feature in important_features:

    df = summary[
        summary["feature"] == feature
    ].copy()

    df["group"] = pd.Categorical(
        df["group"],
        categories=group_order,
        ordered=True
    )

    df = df.sort_values("group")

    plt.figure(figsize=(11, 6))

    plt.bar(
        df["group"],
        df["median"]
    )

    plt.ylabel(feature)
    plt.xlabel("Research group")

    plt.title(
        f"{feature}: detector behaviour groups"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    filename = (
        "feature_"
        + feature
        + "_groups.png"
    )

    plt.savefig(
        RESULTS / filename,
        dpi=300
    )

    plt.close()

    print(
        "Saved:",
        RESULTS / filename
    )


print("\n========================================")
print("PHASE 5 STEP 2 COMPLETE")
print("========================================")