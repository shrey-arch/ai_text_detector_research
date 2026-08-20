import pandas as pd
import numpy as np
from pathlib import Path

RESULTS = Path("results")

INPUT_FILE = (
    RESULTS / "phase7_final_research_evidence.csv"
)

OUTPUT_FILE = (
    RESULTS / "phase7_research_contribution_ranking.csv"
)


# ============================================================
# LOAD
# ============================================================

print("Loading final research evidence...")

df = pd.read_csv(INPUT_FILE)

print(
    "Rows:",
    len(df)
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = [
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

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )


# ============================================================
# ABSOLUTE VALUES
# ============================================================

df["abs_edit_rho"] = (
    df["spearman_vs_edit"]
    .abs()
)

df["abs_linguistic_rho"] = (
    df["linguistic_rho"]
    .abs()
)

df["abs_lr_rho"] = (
    df["tfidf_lr_rho"]
    .abs()
)

df["abs_svm_rho"] = (
    df["tfidf_svm_rho"]
    .abs()
)


# ============================================================
# DETECTOR STRENGTH
# ============================================================

detector_values = df[
    [
        "abs_linguistic_rho",
        "abs_lr_rho",
        "abs_svm_rho"
    ]
]

df["mean_detector_strength"] = (
    detector_values.mean(axis=1)
)

df["max_detector_strength"] = (
    detector_values.max(axis=1)
)

df["detector_consistency"] = (
    (
        np.sign(
            df[
                "linguistic_rho"
            ]
        )
        ==
        np.sign(
            df[
                "tfidf_lr_rho"
            ]
        )
    ).astype(int)
    +
    (
        np.sign(
            df[
                "tfidf_lr_rho"
            ]
        )
        ==
        np.sign(
            df[
                "tfidf_svm_rho"
            ]
        )
    ).astype(int)
) / 2


# ============================================================
# HUMANIZATION CHANGE STRENGTH
# ============================================================

df["abs_mean_change"] = (
    df["mean_change"]
    .abs()
)


# ============================================================
# EVIDENCE SCORE
# ============================================================

# We deliberately keep this as a ranking score,
# NOT as a statistical significance claim.

df["evidence_score"] = (
    df["abs_mean_change"]
    .rank(pct=True)

    +

    df["abs_edit_rho"]
    .rank(pct=True)

    +

    df["mean_detector_strength"]
    .rank(pct=True)

    +

    df[
        "phase5_disagreement"
    ].astype(int)

    +

    df[
        "phase6_humanization_change"
    ].astype(int)

    +

    df[
        "phase7_detector_relationship"
    ].astype(int)
)


# ============================================================
# NORMALIZED SCORE
# ============================================================

df["evidence_score_normalized"] = (
    df["evidence_score"]
    /
    df["evidence_score"].max()
)


# ============================================================
# TIER ASSIGNMENT
# ============================================================

def assign_tier(row):

    score = (
        row[
            "evidence_score_normalized"
        ]
    )

    detector_strength = (
        row[
            "mean_detector_strength"
        ]
    )

    edit_strength = (
        row[
            "abs_edit_rho"
        ]
    )

    feature_change = (
        row[
            "abs_mean_change"
        ]
    )

    if (
        score >= 0.75
        and detector_strength >= 0.05
        and edit_strength >= 0.15
    ):
        return "Tier 1 - Strong"

    elif (
        score >= 0.45
        and (
            detector_strength >= 0.03
            or edit_strength >= 0.10
        )
    ):
        return "Tier 2 - Moderate"

    else:
        return "Tier 3 - Weak/Overlap Only"


df["evidence_tier"] = (
    df.apply(
        assign_tier,
        axis=1
    )
)


# ============================================================
# RANK
# ============================================================

df = df.sort_values(
    [
        "evidence_score_normalized",
        "mean_detector_strength"
    ],
    ascending=False
).reset_index(
    drop=True
)

df["research_rank"] = (
    np.arange(
        1,
        len(df) + 1
    )
)


# ============================================================
# PRINT TIER DISTRIBUTION
# ============================================================

print(
    "\n========================================"
)

print(
    "RESEARCH EVIDENCE TIERS"
)

print(
    "========================================"
)

print(
    df[
        "evidence_tier"
    ].value_counts()
)


# ============================================================
# TOP FEATURES
# ============================================================

print(
    "\n========================================"
)

print(
    "TOP RESEARCH FEATURES"
)

print(
    "========================================"
)

display_columns = [
    "research_rank",
    "feature",
    "evidence_tier",
    "mean_change",
    "spearman_vs_edit",
    "linguistic_rho",
    "tfidf_lr_rho",
    "tfidf_svm_rho",
    "mean_detector_strength",
    "evidence_score_normalized"
]

print(
    df[
        display_columns
    ]
    .head(20)
    .to_string(
        index=False
    )
)


# ============================================================
# TIER 1
# ============================================================

tier1 = df[
    df[
        "evidence_tier"
    ]
    ==
    "Tier 1 - Strong"
]

print(
    "\n========================================"
)

print(
    "TIER 1 — STRONGEST CANDIDATES"
)

print(
    "========================================"
)

if len(tier1):

    print(
        tier1[
            display_columns
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No features met the Tier 1 criteria."
    )


# ============================================================
# DETECTOR-SPECIFIC TOP FEATURES
# ============================================================

print(
    "\n========================================"
)

print(
    "TOP FEATURES BY DETECTOR"
)

print(
    "========================================"
)

for detector, column in [
    (
        "Linguistic",
        "abs_linguistic_rho"
    ),
    (
        "TF-IDF Logistic Regression",
        "abs_lr_rho"
    ),
    (
        "TF-IDF SVM",
        "abs_svm_rho"
    )
]:

    print(
        f"\n{detector}"
    )

    print(
        df[
            [
                "feature",
                column,
                "mean_change",
                "spearman_vs_edit"
            ]
        ]
        .sort_values(
            column,
            ascending=False
        )
        .head(10)
        .to_string(
            index=False
        )
    )


# ============================================================
# STRONG HUMANIZATION FEATURES
# ============================================================

print(
    "\n========================================"
)

print(
    "FEATURES MOST STRONGLY CHANGING WITH EDIT LEVEL"
)

print(
    "========================================"
)

print(
    df[
    [
        "feature",
        "mean_change",
        "spearman_vs_edit",
        "abs_edit_rho",
        "mean_detector_strength"
    ]
]
.sort_values(
    "abs_edit_rho",
    ascending=False
)
.head(15)
.to_string(
    index=False
)
)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "\n========================================"
)

print(
    "PHASE 7 FINAL SYNTHESIS STEP 2 COMPLETE"
)

print(
    "========================================"
)

print(
    "Saved:",
    OUTPUT_FILE
)