import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("results")


# ============================================================
# FILES
# ============================================================

RANKING_FILE = (
    RESULTS /
    "phase7_research_contribution_ranking.csv"
)

RHO_FILE = (
    RESULTS /
    "phase7_cross_detector_rho_matrix.csv"
)

HUMANIZATION_FILE = (
    RESULTS /
    "combined_humanization_results.csv"
)

FEATURE_FILE = (
    RESULTS /
    "phase7_individual_feature_changes.csv"
)


# ============================================================
# LOAD
# ============================================================

print("Loading Phase 7 synthesis data...")

ranking = pd.read_csv(
    RANKING_FILE
)

rho = pd.read_csv(
    RHO_FILE,
    index_col=0
)

humanization = pd.read_csv(
    HUMANIZATION_FILE
)

features = pd.read_csv(
    FEATURE_FILE
)

print(
    "Ranking rows:",
    len(ranking)
)

print(
    "Humanization rows:",
    len(humanization)
)

print(
    "Feature rows:",
    len(features)
)


# ============================================================
# FIGURE 1
# DETECTOR COLLAPSE CURVES
# ============================================================

print(
    "\nCreating Figure 1..."
)

plt.figure()

plt.plot(
    humanization[
        "actual_edit_percentage"
    ],
    humanization[
        "linguistic_ai_detection_rate"
    ],
    marker="o",
    label="Linguistic"
)

plt.plot(
    humanization[
        "actual_edit_percentage"
    ],
    humanization[
        "lr_ai_detection_rate"
    ],
    marker="o",
    label="TF-IDF Logistic Regression"
)

plt.plot(
    humanization[
        "actual_edit_percentage"
    ],
    humanization[
        "svm_ai_detection_rate"
    ],
    marker="o",
    label="TF-IDF Linear SVM"
)

plt.axhline(
    0.50,
    linestyle="--",
    label="50% detection"
)

plt.xlabel(
    "Actual humanization / edit percentage"
)

plt.ylabel(
    "AI detection rate"
)

plt.title(
    "Detector Performance Under Progressive Humanization"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS /
    "phase7_figure1_detector_collapse.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 2
# FEATURE × DETECTOR HEATMAP
# ============================================================

print(
    "Creating Figure 2..."
)

heatmap_features = (
    ranking
    .sort_values(
        "evidence_score_normalized",
        ascending=False
    )
    .head(20)
    [
        "feature"
    ]
    .tolist()
)

heatmap = rho.reindex(
    heatmap_features
)

heatmap = heatmap[
    [
        column
        for column in [
            "linguistic",
            "tfidf_lr",
            "tfidf_svm"
        ]
        if column in heatmap.columns
    ]
]

plt.figure(
    figsize=(8, 10)
)

plt.imshow(
    heatmap.values,
    aspect="auto"
)

plt.xticks(
    range(
        len(
            heatmap.columns
        )
    ),
    [
        "Linguistic",
        "TF-IDF LR",
        "TF-IDF SVM"
    ]
)

plt.yticks(
    range(
        len(
            heatmap.index
        )
    ),
    heatmap.index
)

plt.colorbar(
    label="Mean Spearman correlation"
)

plt.title(
    "Feature–Detector Relationships During Humanization"
)

plt.tight_layout()

plt.savefig(
    RESULTS /
    "phase7_figure2_feature_detector_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 3
# RESEARCH EVIDENCE RANKING
# ============================================================

print(
    "Creating Figure 3..."
)

top = (
    ranking
    .sort_values(
        "evidence_score_normalized",
        ascending=True
    )
    .tail(15)
)

plt.figure(
    figsize=(9, 7)
)

plt.barh(
    top[
        "feature"
    ],
    top[
        "evidence_score_normalized"
    ]
)

plt.xlabel(
    "Normalized evidence score"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top Linguistic Features by Research Evidence"
)

plt.tight_layout()

plt.savefig(
    RESULTS /
    "phase7_figure3_feature_evidence_ranking.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 4
# TOP HUMANIZATION FEATURE TRAJECTORIES
# ============================================================

print(
    "Creating Figure 4..."
)

top_trajectory_features = [
    "stopword_ratio",
    "word_length_std",
    "noun_ratio",
    "repetition_ratio",
    "type_token_ratio",
    "auxiliary_ratio"
]

available = [
    f
    for f in top_trajectory_features
    if f in features.columns
]

grouped = (
    features
    .groupby(
        "humanization_level"
    )[available]
    .mean()
)

for feature in available:

    plt.figure()

    plt.plot(
        grouped.index,
        grouped[
            feature
        ],
        marker="o"
    )

    plt.xlabel(
        "Humanization level"
    )

    plt.ylabel(
        feature
    )

    plt.title(
        f"Change in {feature} During Humanization"
    )

    plt.tight_layout()

    safe_name = (
        feature
        .replace(
            "/",
            "_"
        )
    )

    plt.savefig(
        RESULTS /
        f"phase7_feature_trajectory_{safe_name}.png",
        dpi=300
    )

    plt.close()


# ============================================================
# FIGURE 5
# MEAN DETECTOR DETECTION
# ============================================================

print(
    "Creating Figure 5..."
)

plt.figure()

plt.plot(
    humanization[
        "actual_edit_percentage"
    ],
    humanization[
        "mean_detector_detection"
    ],
    marker="o"
)

plt.axhline(
    0.50,
    linestyle="--",
    label="50%"
)

plt.xlabel(
    "Actual humanization / edit percentage"
)

plt.ylabel(
    "Mean detector AI detection rate"
)

plt.title(
    "Overall Detector Degradation Under Humanization"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS /
    "phase7_figure5_mean_detector_collapse.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 6
# DETECTOR DISAGREEMENT RANGE
# ============================================================

print(
    "Creating Figure 6..."
)

plt.figure()

plt.plot(
    humanization[
        "actual_edit_percentage"
    ],
    humanization[
        "detector_detection_range"
    ],
    marker="o"
)

plt.xlabel(
    "Actual humanization / edit percentage"
)

plt.ylabel(
    "Detection-rate range across detectors"
)

plt.title(
    "Increasing Detector Disagreement Under Humanization"
)

plt.tight_layout()

plt.savefig(
    RESULTS /
    "phase7_figure6_detector_disagreement_range.png",
    dpi=300
)

plt.close()


# ============================================================
# SAVE FIGURE INDEX
# ============================================================

figure_index = pd.DataFrame({

    "figure": [
        "Figure 1",
        "Figure 2",
        "Figure 3",
        "Figure 4a",
        "Figure 4b",
        "Figure 4c",
        "Figure 4d",
        "Figure 4e",
        "Figure 4f",
        "Figure 5",
        "Figure 6"
    ],

    "description": [
        "Detector performance under progressive humanization",
        "Feature-detector relationship heatmap",
        "Research evidence ranking",
        "Stopword ratio trajectory",
        "Word length standard deviation trajectory",
        "Noun ratio trajectory",
        "Repetition ratio trajectory",
        "Type-token ratio trajectory",
        "Auxiliary ratio trajectory",
        "Mean detector degradation",
        "Detector disagreement range"
    ]
})

figure_index.to_csv(
    RESULTS /
    "phase7_final_figure_index.csv",
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print(
    "\n========================================"
)

print(
    "PHASE 7 FINAL SYNTHESIS STEP 3 COMPLETE"
)

print(
    "========================================"
)

print(
    "Generated research figures:"
)

for file in sorted(
    RESULTS.glob(
        "phase7_figure*.png"
    )
):

    print(
        file
    )

print(
    "\nSaved figure index:"
)

print(
    RESULTS /
    "phase7_final_figure_index.csv"
)