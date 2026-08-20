import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

TRAIN_FILE = (
    DATA_DIR /
    "length_controlled_sample.csv"
)

HUMANIZATION_FEATURE_FILE = (
    RESULTS_DIR /
    "phase7_individual_feature_changes.csv"
)


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [13, 21, 42, 77, 123]

TOP_K = 15


# ============================================================
# LOAD DATA
# ============================================================

print("Loading training data...")

base = pd.read_csv(
    TRAIN_FILE
)

print(
    "Training rows:",
    len(base)
)


# ============================================================
# LOAD HUMANIZATION FEATURES
# ============================================================

print("\nLoading humanization feature data...")

features = pd.read_csv(
    HUMANIZATION_FEATURE_FILE
)

print(
    "Feature rows:",
    len(features)
)


# ============================================================
# FEATURE LIST
# ============================================================

exclude = {
    "original_id",
    "humanization_level",
    "actual_edit_percentage",
    "linguistic_prediction",
    "linguistic_ai_probability",
    "lr_prediction",
    "lr_ai_probability",
    "svm_prediction",
    "svm_ai_probability"
}

feature_columns = [
    c for c in features.columns
    if (
        c not in exclude
        and not c.endswith("_original")
        and not c.endswith("_change")
        and not c.endswith("_abs_change")
        and not c.endswith("_prediction")
    )
]

print(
    "\nNumber of candidate features:",
    len(feature_columns)
)


# ============================================================
# LINGUISTIC FEATURES FROM ORIGINAL DATA
# ============================================================

lexical_file = (
    RESULTS_DIR /
    "lexical_features.csv"
)

syntactic_file = (
    RESULTS_DIR /
    "syntactic_features.csv"
)

lexical = pd.read_csv(
    lexical_file
)

syntactic = pd.read_csv(
    syntactic_file
)

ling_features = pd.concat(
    [
        lexical,
        syntactic
    ],
    axis=1
)

ling_features = (
    ling_features.loc[
        :,
        ~ling_features.columns.duplicated()
    ]
)


# ============================================================
# USE PHASE 7 FEATURE SET
# ============================================================

feature_columns = [
    c for c in feature_columns
    if c in ling_features.columns
]

print(
    "Usable linguistic features:",
    len(feature_columns)
)


# ============================================================
# LABELS
# ============================================================

y = (
    base["source"]
    .map({
        "human": 0,
        "ai": 1
    })
    .values
)


# ============================================================
# MULTI-SEED FEATURE RANKING
# ============================================================

ranking_rows = []


for seed in SEEDS:

    print("\n========================================")
    print(
        f"SEED {seed}"
    )
    print("========================================")


    # --------------------------------------------------------
    # SPLIT
    # --------------------------------------------------------

    train_idx, test_idx = train_test_split(
        np.arange(len(base)),
        test_size=0.20,
        random_state=seed,
        stratify=base["source"]
    )


    X = (
        ling_features[
            feature_columns
        ]
        .fillna(0)
    )


    X_train = X.iloc[
        train_idx
    ]

    y_train = y[
        train_idx
    ]


    # --------------------------------------------------------
    # STANDARDIZE
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = LogisticRegression(
        max_iter=1000,
        random_state=seed
    )

    model.fit(
        X_train_scaled,
        y_train
    )


    # --------------------------------------------------------
    # COEFFICIENT IMPORTANCE
    # --------------------------------------------------------

    coefficients = model.coef_[0]

    ranking = pd.DataFrame({

        "feature":
            feature_columns,

        "coefficient":
            coefficients,

        "absolute_coefficient":
            np.abs(coefficients)
    })


    ranking = ranking.sort_values(
        "absolute_coefficient",
        ascending=False
    ).reset_index(
        drop=True
    )


    ranking[
        "rank"
    ] = np.arange(
        1,
        len(ranking) + 1
    )


    # --------------------------------------------------------
    # SAVE TOP FEATURES
    # --------------------------------------------------------

    top = ranking.head(
        TOP_K
    )

    for _, row in top.iterrows():

        ranking_rows.append({

            "seed":
                seed,

            "feature":
                row["feature"],

            "rank":
                row["rank"],

            "coefficient":
                row["coefficient"],

            "absolute_coefficient":
                row["absolute_coefficient"]
        })


    print(
        "\nTop features:"
    )

    print(
        top[
            [
                "rank",
                "feature",
                "absolute_coefficient"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# RAW RANKINGS
# ============================================================

rankings = pd.DataFrame(
    ranking_rows
)


# ============================================================
# FEATURE STABILITY SUMMARY
# ============================================================

summary_rows = []


for feature, group in rankings.groupby(
    "feature"
):

    ranks = group[
        "rank"
    ]

    summary_rows.append({

        "feature":
            feature,

        "seeds_present":
            len(group),

        "presence_rate":
            len(group) / len(SEEDS),

        "mean_rank":
            ranks.mean(),

        "median_rank":
            ranks.median(),

        "std_rank":
            ranks.std(),

        "best_rank":
            ranks.min(),

        "worst_rank":
            ranks.max(),

        "mean_absolute_coefficient":
            group[
                "absolute_coefficient"
            ].mean()
    })


summary = pd.DataFrame(
    summary_rows
)


summary = summary.sort_values(
    [
        "presence_rate",
        "mean_rank"
    ],
    ascending=[
        False,
        True
    ]
).reset_index(
    drop=True
)


# ============================================================
# PHASE 7 TOP FEATURES CHECK
# ============================================================

phase7_top_features = [
    "stopword_ratio",
    "word_length_std",
    "noun_ratio",
    "auxiliary_ratio",
    "avg_word_length",
    "object_ratio",
    "proper_noun_ratio",
    "avg_dependency_depth",
    "preposition_ratio",
    "type_token_ratio",
    "repetition_ratio",
    "verb_ratio"
]


summary[
    "phase7_top_feature"
] = summary[
    "feature"
].isin(
    phase7_top_features
)


# ============================================================
# SAVE
# ============================================================

raw_file = (
    RESULTS_DIR /
    "phase8_feature_rankings_by_seed.csv"
)

summary_file = (
    RESULTS_DIR /
    "phase8_feature_ranking_stability.csv"
)

rankings.to_csv(
    raw_file,
    index=False
)

summary.to_csv(
    summary_file,
    index=False
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 3 — FEATURE RANKING STABILITY")
print("========================================")

print(
    "\nMost stable features:"
)

print(
    summary.head(
        20
    ).to_string(
        index=False
    )
)


print("\n========================================")
print("PHASE 7 TOP FEATURES")
print("========================================")

print(
    summary[
        summary[
            "phase7_top_feature"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# OVERLAP BETWEEN SEEDS
# ============================================================

top_sets = []

for seed in SEEDS:

    seed_features = set(
        rankings[
            rankings["seed"] == seed
        ]
        .sort_values("rank")
        .head(TOP_K)[
            "feature"
        ]
    )

    top_sets.append(
        seed_features
    )


pairwise_overlaps = []

for i in range(
    len(SEEDS)
):

    for j in range(
        i + 1,
        len(SEEDS)
    ):

        intersection = (
            top_sets[i]
            &
            top_sets[j]
        )

        union = (
            top_sets[i]
            |
            top_sets[j]
        )

        jaccard = (
            len(intersection)
            /
            len(union)
        )

        pairwise_overlaps.append({

            "seed_a":
                SEEDS[i],

            "seed_b":
                SEEDS[j],

            "top_k_overlap":
                len(intersection),

            "jaccard_similarity":
                jaccard
        })


overlap = pd.DataFrame(
    pairwise_overlaps
)


overlap_file = (
    RESULTS_DIR /
    "phase8_feature_ranking_overlap.csv"
)

overlap.to_csv(
    overlap_file,
    index=False
)


print("\n========================================")
print("TOP-K RANKING OVERLAP")
print("========================================")

print(
    overlap.to_string(
        index=False
    )
)


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 3 COMPLETE")
print("========================================")

print(
    "Saved:",
    raw_file
)

print(
    "Saved:",
    summary_file
)

print(
    "Saved:",
    overlap_file
)