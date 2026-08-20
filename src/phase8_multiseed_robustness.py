import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

TRAIN_FILE = (
    DATA_DIR /
    "length_controlled_sample.csv"
)

HUMANIZATION_FILE = (
    DATA_DIR /
    "humanization_dataset.csv"
)


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [
    13,
    21,
    42,
    77,
    123
]

MAX_FEATURES = 100000


# ============================================================
# LOAD DATA
# ============================================================

print("Loading datasets...")

base = pd.read_csv(
    TRAIN_FILE
)

humanization = pd.read_csv(
    HUMANIZATION_FILE
)

print(
    "Training dataset:",
    len(base)
)

print(
    "Humanization dataset:",
    len(humanization)
)


# ============================================================
# LABELS
# ============================================================

base["label"] = (
    base["source"]
    .map({
        "human": 0,
        "ai": 1
    })
)


# ============================================================
# HUMANIZATION LEVELS
# ============================================================

levels = sorted(
    humanization[
        "humanization_level"
    ].unique()
)


# ============================================================
# RESULTS
# ============================================================

all_results = []


# ============================================================
# MULTI-SEED EXPERIMENT
# ============================================================

for seed in SEEDS:

    print("\n========================================")
    print(
        f"SEED {seed}"
    )
    print("========================================")

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    train_df, test_df = train_test_split(
        base,
        test_size=0.20,
        random_state=seed,
        stratify=base["source"]
    )

    print(
        "Training rows:",
        len(train_df)
    )

    print(
        "Testing rows:",
        len(test_df)
    )


    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    print(
        "Building TF-IDF..."
    )

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(
        train_df["text"].fillna("")
    )

    y_train = train_df["label"].values


    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    print(
        "Training Logistic Regression..."
    )

    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=seed
    )

    lr_model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # LINEAR SVM
    # --------------------------------------------------------

    print(
        "Training Linear SVM..."
    )

    svm_model = LinearSVC(
        random_state=seed
    )

    svm_model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # HUMANIZATION TEST
    # --------------------------------------------------------

    for level in levels:

        subset = humanization[
            humanization[
                "humanization_level"
            ] == level
        ]

        texts = (
            subset[
                "modified_text"
            ]
            .fillna("")
            .tolist()
        )

        X_text = vectorizer.transform(
            texts
        )


        # Predictions

        lr_pred = lr_model.predict(
            X_text
        )

        svm_pred = svm_model.predict(
            X_text
        )


        # All humanization samples
        # originate from AI.

        lr_detection = (
            lr_pred == 1
        ).mean()

        svm_detection = (
            svm_pred == 1
        ).mean()


        actual_edit = (
            subset[
                "actual_edit_percentage"
            ]
            .mean()
        )


        all_results.append({

            "seed":
                seed,

            "requested_level":
                level,

            "actual_edit_percentage":
                actual_edit,

            "texts":
                len(subset),

            "lr_ai_detection_rate":
                lr_detection,

            "svm_ai_detection_rate":
                svm_detection
        })


    print(
        f"Seed {seed} complete."
    )


# ============================================================
# SAVE RAW RESULTS
# ============================================================

results = pd.DataFrame(
    all_results
)

raw_file = (
    RESULTS_DIR /
    "phase8_multiseed_results.csv"
)

results.to_csv(
    raw_file,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = (
    results
    .groupby(
        "requested_level"
    )
    .agg({

        "actual_edit_percentage":
            ["mean", "std"],

        "lr_ai_detection_rate":
            ["mean", "std", "min", "max"],

        "svm_ai_detection_rate":
            ["mean", "std", "min", "max"]
    })
)

summary.columns = [
    "_".join(col)
    for col in summary.columns
]

summary = summary.reset_index()


# ============================================================
# COLLAPSE STABILITY
# ============================================================

collapse_rows = []


for seed in SEEDS:

    seed_df = results[
        results["seed"] == seed
    ].sort_values(
        "actual_edit_percentage"
    )

    for detector in [
        "lr_ai_detection_rate",
        "svm_ai_detection_rate"
    ]:

        below = seed_df[
            seed_df[
                detector
            ] < 0.50
        ]

        if len(below) > 0:

            first = below.iloc[0]

            collapse_rows.append({

                "seed":
                    seed,

                "detector":
                    detector,

                "collapse_requested_level":
                    first[
                        "requested_level"
                    ],

                "collapse_actual_edit_percentage":
                    first[
                        "actual_edit_percentage"
                    ],

                "detection_rate":
                    first[
                        detector
                    ]
            })

        else:

            collapse_rows.append({

                "seed":
                    seed,

                "detector":
                    detector,

                "collapse_requested_level":
                    np.nan,

                "collapse_actual_edit_percentage":
                    np.nan,

                "detection_rate":
                    np.nan
            })


collapse = pd.DataFrame(
    collapse_rows
)

collapse_file = (
    RESULTS_DIR /
    "phase8_collapse_stability.csv"
)

collapse.to_csv(
    collapse_file,
    index=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 1 — MULTI-SEED ROBUSTNESS")
print("========================================")

print("\nDetection-rate stability:")

print(
    summary.to_string(
        index=False
    )
)

print("\nCollapse stability:")

print(
    collapse.to_string(
        index=False
    )
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========================================")
print("PHASE 8 STEP 1 COMPLETE")
print("========================================")

print(
    "\nSaved:"
)

print(
    raw_file
)

print(
    summary_file
    if False
    else RESULTS_DIR /
    "phase8_multiseed_summary.csv"
)

print(
    collapse_file
)


# Save summary separately

summary.to_csv(
    RESULTS_DIR /
    "phase8_multiseed_summary.csv",
    index=False
)