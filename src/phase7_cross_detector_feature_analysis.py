import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = Path("results")

INPUT_FILE = (
    RESULTS_DIR /
    "phase7_cross_detector_dataset.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "phase7_cross_detector_feature_analysis.csv"
)

RHO_MATRIX_FILE = (
    RESULTS_DIR /
    "phase7_cross_detector_rho_matrix.csv"
)


FEATURES = [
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
    "uppercase_density",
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
    "max_dependency_depth",
]


DETECTORS = {
    "linguistic": "linguistic_ai_probability",
    "tfidf_lr": "lr_ai_probability",
    "tfidf_svm": "svm_ai_probability",
}


# ============================================================
# LOAD
# ============================================================

print("Loading cross-detector dataset...")

df = pd.read_csv(INPUT_FILE)

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)


# ============================================================
# CHECK DETECTORS
# ============================================================

print(
    "\nDetector probability columns:"
)

for detector, column in DETECTORS.items():

    if column not in df.columns:
        raise ValueError(
            f"Missing detector column: {column}"
        )

    print(
        f"{detector}: {column}"
    )


# ============================================================
# HUMANIZATION LEVELS
# ============================================================

levels = sorted(
    df[
        "humanization_level"
    ].unique()
)

print(
    "\nHumanization levels:",
    levels
)


# ============================================================
# WITHIN-LEVEL ANALYSIS
# ============================================================

results = []


for detector, detector_column in DETECTORS.items():

    print(
        f"\nAnalyzing {detector}..."
    )

    for feature in FEATURES:

        change_column = (
            f"{feature}_change"
        )

        if change_column not in df.columns:
            continue

        level_results = []


        for level in levels:

            subset = df[
                df[
                    "humanization_level"
                ] == level
            ][
                [
                    change_column,
                    detector_column
                ]
            ].dropna()


            if len(subset) < 20:
                continue


            if (
                subset[
                    change_column
                ].nunique() < 2
            ):
                continue


            if (
                subset[
                    detector_column
                ].nunique() < 2
            ):
                continue


            rho, p = spearmanr(
                subset[
                    change_column
                ],
                subset[
                    detector_column
                ]
            )


            level_results.append(
                {
                    "level": level,
                    "rho": rho,
                    "p": p,
                    "n": len(subset)
                }
            )


        if not level_results:
            continue


        level_df = pd.DataFrame(
            level_results
        )


        rhos = level_df["rho"]

        p_values = level_df["p"]


        positive_levels = int(
            (rhos > 0).sum()
        )

        negative_levels = int(
            (rhos < 0).sum()
        )


        results.append(
            {
                "detector":
                    detector,

                "feature":
                    feature,

                "levels_analyzed":
                    len(rhos),

                "mean_rho":
                    rhos.mean(),

                "median_rho":
                    rhos.median(),

                "mean_absolute_rho":
                    rhos.abs().mean(),

                "positive_levels":
                    positive_levels,

                "negative_levels":
                    negative_levels,

                "direction_consistency":
                    max(
                        positive_levels,
                        negative_levels
                    ) / len(rhos),

                "min_p":
                    p_values.min(),

                "significant_levels":
                    int(
                        (
                            p_values < 0.05
                        ).sum()
                    )
            }
        )


results_df = pd.DataFrame(
    results
)


# ============================================================
# FDR CORRECTION
# ============================================================

results_df[
    "adjusted_min_p"
] = np.nan


for detector in DETECTORS:

    mask = (
        results_df[
            "detector"
        ] == detector
    )

    p_values = (
        results_df.loc[
            mask,
            "min_p"
        ]
        .fillna(1.0)
    )


    adjusted = multipletests(
        p_values,
        method="fdr_bh"
    )[1]


    results_df.loc[
        mask,
        "adjusted_min_p"
    ] = adjusted


results_df[
    "significant_after_fdr"
] = (
    results_df[
        "adjusted_min_p"
    ] < 0.05
)


# ============================================================
# DETECTOR-SPECIFIC TOP FEATURES
# ============================================================

for detector in DETECTORS:

    print(
        "\n========================================"
    )

    print(
        f"{detector.upper()} — TOP FEATURES"
    )

    print(
        "========================================"
    )


    subset = results_df[
        results_df[
            "detector"
        ] == detector
    ].sort_values(
        "mean_absolute_rho",
        ascending=False
    )


    print(
        subset[
            [
                "feature",
                "mean_rho",
                "median_rho",
                "mean_absolute_rho",
                "direction_consistency",
                "significant_levels",
                "adjusted_min_p",
                "significant_after_fdr"
            ]
        ]
        .head(15)
        .to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )


# ============================================================
# CROSS-DETECTOR RHO MATRIX
# ============================================================

print(
    "\n========================================"
)

print(
    "CROSS-DETECTOR RHO MATRIX"
)

print(
    "========================================"
)


rho_matrix = results_df.pivot(
    index="feature",
    columns="detector",
    values="mean_rho"
)


print(
    rho_matrix.to_string(
        float_format=lambda x:
        f"{x:.4f}"
    )
)


# ============================================================
# DIRECTION AGREEMENT
# ============================================================

direction_matrix = rho_matrix.map(
    lambda x:
        "+" if x > 0
        else "-"
        if x < 0
        else "0"
)


direction_matrix[
    "pattern"
] = direction_matrix.apply(
    lambda row:
        "|".join(
            row[
                detector
            ]
            for detector in DETECTORS
            if detector in row.index
        ),
    axis=1
)


print(
    "\n========================================"
)

print(
    "DIRECTION AGREEMENT"
)

print(
    "========================================"
)


print(
    direction_matrix[
        "pattern"
    ].value_counts()
)


# ============================================================
# HIGH-CONSISTENCY FEATURES
# ============================================================

consistent = results_df[
    results_df[
        "direction_consistency"
    ] >= 0.8
].copy()


print(
    "\n========================================"
)

print(
    "HIGH-CONSISTENCY FEATURE RELATIONSHIPS"
)

print(
    "========================================"
)


for detector in DETECTORS:

    subset = consistent[
        consistent[
            "detector"
        ] == detector
    ].sort_values(
        "mean_absolute_rho",
        ascending=False
    )


    print(
        f"\n{detector}:"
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
        .head(15)
        .to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


rho_matrix.to_csv(
    RHO_MATRIX_FILE
)


print(
    "\n========================================"
)

print(
    "PHASE 7 STEP 5 COMPLETE"
)

print(
    "========================================"
)

print(
    "Saved:",
    OUTPUT_FILE
)

print(
    "Saved:",
    RHO_MATRIX_FILE
)