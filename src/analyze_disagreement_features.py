import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler

RESULTS_DIR = Path("results")


# ============================================================
# LOAD DATA
# ============================================================

print("Loading files...")

pred = pd.read_csv(
    RESULTS_DIR / "detector_predictions_analyzed.csv"
)

lexical = pd.read_csv(
    RESULTS_DIR / "lexical_features.csv"
)

syntactic = pd.read_csv(
    RESULTS_DIR / "syntactic_features.csv"
)

perplexity = pd.read_csv(
    RESULTS_DIR / "perplexity_features_10k.csv"
)

burstiness = pd.read_csv(
    RESULTS_DIR / "burstiness_features_10k.csv"
)

entropy = pd.read_csv(
    RESULTS_DIR / "entropy_features_10k.csv"
)

print("Prediction rows:", len(pred))
print("Lexical rows:", len(lexical))
print("Syntactic rows:", len(syntactic))


# ============================================================
# IMPORTANT:
# FEATURE FILES WERE GENERATED FROM THE SAME 40K DATASET
# ============================================================

# Keep only the features we need.

lexical_cols = [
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
    "uppercase_density"
]

syntactic_cols = [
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

perplexity_cols = [
    "perplexity"
]

burstiness_cols = [
    "sentence_burstiness",
    "word_burstiness",
    "combined_burstiness"
]

entropy_cols = [
    "word_entropy",
    "normalized_word_entropy",
    "bigram_entropy",
    "pos_entropy"
]


# ============================================================
# MERGE FEATURE DATA
# ============================================================

features = pd.concat(
    [
        lexical[lexical_cols],
        syntactic[syntactic_cols],
        perplexity[perplexity_cols],
        burstiness[burstiness_cols],
        entropy[entropy_cols]
    ],
    axis=1
)

print(
    "\nTotal feature columns:",
    len(features.columns)
)


# ============================================================
# MATCH FEATURES TO TEST SET
# ============================================================

# detector_predictions_analyzed.csv contains the test texts
# in the same deterministic test split created with seed 42.

# Reconstruct the original 40k row indices through the text.

base = pd.read_csv(
    "data/length_controlled_sample.csv"
)

base["row_index"] = np.arange(
    len(base)
)

pred = pred.merge(
    base[
        ["text", "row_index"]
    ],
    on="text",
    how="left"
)

# Check matching

matched = pred["row_index"].notna().sum()

print(
    f"Matched feature rows: {matched}/{len(pred)}"
)

if matched != len(pred):

    raise ValueError(
        "Some test texts could not be matched "
        "to the feature dataset."
    )


pred["row_index"] = (
    pred["row_index"]
    .astype(int)
)


# Attach features

feature_matrix = features.copy()

feature_matrix["row_index"] = (
    np.arange(
        len(feature_matrix)
    )
)

pred = pred.merge(
    feature_matrix,
    on="row_index",
    how="left"
)


# ============================================================
# CREATE RESEARCH GROUPS
# ============================================================

# Majority prediction already exists in the file.

pred["group"] = "other"


# ------------------------------------------------------------
# AI GROUPS
# ------------------------------------------------------------

pred.loc[
    (
        (pred["actual"] == 1) &
        (pred["all_correct"])
    ),
    "group"
] = "AI_all_correct"


pred.loc[
    (
        (pred["actual"] == 1) &
        (pred["agreement"] == "disagreement") &
        (pred["majority_prediction"] == 1)
    ),
    "group"
] = "AI_disagreement_correct"


pred.loc[
    (
        (pred["actual"] == 1) &
        (pred["majority_prediction"] == 0)
    ),
    "group"
] = "AI_detection_failure"


# ------------------------------------------------------------
# HUMAN GROUPS
# ------------------------------------------------------------

pred.loc[
    (
        (pred["actual"] == 0) &
        (pred["all_correct"])
    ),
    "group"
] = "Human_all_correct"


pred.loc[
    (
        (pred["actual"] == 0) &
        (pred["agreement"] == "disagreement") &
        (pred["majority_prediction"] == 0)
    ),
    "group"
] = "Human_disagreement_correct"


pred.loc[
    (
        (pred["actual"] == 0) &
        (pred["majority_prediction"] == 1)
    ),
    "group"
] = "Human_detection_failure"


print("\n========================================")
print("RESEARCH GROUP DISTRIBUTION")
print("========================================")

print(
    pred["group"]
    .value_counts()
)


# ============================================================
# FEATURE LIST
# ============================================================

all_features = (
    lexical_cols +
    syntactic_cols +
    perplexity_cols +
    burstiness_cols +
    entropy_cols
)


# ============================================================
# GROUP STATISTICS
# ============================================================

print("\n========================================")
print("GROUP FEATURE STATISTICS")
print("========================================")

groups = [
    "AI_all_correct",
    "AI_disagreement_correct",
    "AI_detection_failure",
    "Human_all_correct",
    "Human_disagreement_correct",
    "Human_detection_failure"
]

summary_rows = []

for group in groups:

    subset = pred[
        pred["group"] == group
    ]

    print(
        f"\n{group}: {len(subset)} texts"
    )

    for feature in all_features:

        values = subset[feature].dropna()

        if len(values) == 0:
            continue

        summary_rows.append({

            "group": group,

            "feature": feature,

            "count": len(values),

            "mean": values.mean(),

            "median": values.median(),

            "std": values.std()
        })


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# STATISTICAL COMPARISON
# ============================================================

def compare_groups(
    group_a,
    group_b
):

    rows = []

    a = pred[
        pred["group"] == group_a
    ]

    b = pred[
        pred["group"] == group_b
    ]

    print(
        f"\nComparing:"
        f"\n  {group_a}"
        f"\n  {group_b}"
    )

    for feature in all_features:

        x = a[feature].dropna()
        y = b[feature].dropna()

        if len(x) < 10 or len(y) < 10:
            continue

        try:

            statistic, p_value = (
                mannwhitneyu(
                    x,
                    y,
                    alternative="two-sided"
                )
            )

        except Exception:

            continue

        # Rank-biserial effect size

        effect = (
            1 -
            (
                2 * statistic /
                (len(x) * len(y))
            )
        )

        rows.append({

            "comparison":
                f"{group_a}_vs_{group_b}",

            "feature":
                feature,

            "group_a_median":
                x.median(),

            "group_b_median":
                y.median(),

            "group_a_mean":
                x.mean(),

            "group_b_mean":
                y.mean(),

            "U_statistic":
                statistic,

            "p_value":
                p_value,

            "effect_size":
                effect,

            "significant":
                p_value < 0.05
        })

    return pd.DataFrame(rows)


# ============================================================
# IMPORTANT COMPARISONS
# ============================================================

print("\n========================================")
print("AI: EASY vs DISAGREEMENT")
print("========================================")

ai_easy_vs_disagreement = compare_groups(
    "AI_all_correct",
    "AI_disagreement_correct"
)


print("\n========================================")
print("AI: DISAGREEMENT vs FAILURE")
print("========================================")

ai_disagreement_vs_failure = compare_groups(
    "AI_disagreement_correct",
    "AI_detection_failure"
)


print("\n========================================")
print("HUMAN: EASY vs DISAGREEMENT")
print("========================================")

human_easy_vs_disagreement = compare_groups(
    "Human_all_correct",
    "Human_disagreement_correct"
)


print("\n========================================")
print("HUMAN: DISAGREEMENT vs FAILURE")
print("========================================")

human_disagreement_vs_failure = compare_groups(
    "Human_disagreement_correct",
    "Human_detection_failure"
)


# ============================================================
# COMBINE TEST RESULTS
# ============================================================

comparisons = pd.concat(
    [
        ai_easy_vs_disagreement,
        ai_disagreement_vs_failure,
        human_easy_vs_disagreement,
        human_disagreement_vs_failure
    ],
    ignore_index=True
)


# ============================================================
# MULTIPLE TEST CORRECTION
# ============================================================

# Bonferroni correction

comparisons["p_adjusted"] = np.minimum(
    comparisons["p_value"] *
    len(comparisons),
    1.0
)

comparisons["significant_adjusted"] = (
    comparisons["p_adjusted"] < 0.05
)


# ============================================================
# TOP DIFFERENTIATING FEATURES
# ============================================================

print("\n========================================")
print("TOP DIFFERENTIATING FEATURES")
print("========================================")

for comparison in comparisons[
    "comparison"
].unique():

    subset = comparisons[
        comparisons["comparison"] ==
        comparison
    ].copy()

    subset = subset.sort_values(
        "p_adjusted"
    )

    print(
        f"\n{comparison}"
    )

    print(
        subset[
            [
                "feature",
                "group_a_median",
                "group_b_median",
                "effect_size",
                "p_adjusted",
                "significant_adjusted"
            ]
        ]
        .head(15)
        .to_string(
            index=False
        )
    )


# ============================================================
# SAVE
# ============================================================

summary.to_csv(
    RESULTS_DIR /
    "disagreement_group_feature_summary.csv",
    index=False
)

comparisons.to_csv(
    RESULTS_DIR /
    "disagreement_feature_tests.csv",
    index=False
)

pred.to_csv(
    RESULTS_DIR /
    "disagreement_groups_with_features.csv",
    index=False
)


print("\n========================================")
print("SAVED")
print("========================================")

print(
    "results/disagreement_group_feature_summary.csv"
)

print(
    "results/disagreement_feature_tests.csv"
)

print(
    "results/disagreement_groups_with_features.csv"
)

print("\nPhase 5 Step 1 complete.")