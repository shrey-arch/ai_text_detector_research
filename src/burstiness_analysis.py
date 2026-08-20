import re
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import ks_2samp

SEED = 42
SAMPLES_PER_CLASS = 5000

DATA_PATH = Path(
    "data/length_controlled_sample.csv"
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

human = df[
    df["source"] == "human"
].sample(
    n=SAMPLES_PER_CLASS,
    random_state=SEED
)

ai = df[
    df["source"] == "ai"
].sample(
    n=SAMPLES_PER_CLASS,
    random_state=SEED
)

sample = pd.concat(
    [human, ai]
).sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

print("\nSample:")
print(sample["source"].value_counts())


# ============================================================
# TEXT PROCESSING
# ============================================================

def get_sentences(text):

    text = str(text)

    # Basic sentence segmentation
    sentences = re.split(
        r"[.!?]+",
        text
    )

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


def get_words(text):

    return re.findall(
        r"\b[A-Za-z]+\b",
        str(text)
    )


# ============================================================
# BURSTINESS
# ============================================================

def coefficient_of_variation(values):

    values = np.asarray(values)

    if len(values) < 2:
        return 0.0

    mean = np.mean(values)

    if mean == 0:
        return 0.0

    return np.std(
        values,
        ddof=1
    ) / mean


def extract_burstiness(text):

    sentences = get_sentences(text)
    words = get_words(text)

    sentence_lengths = [
        len(sentence.split())
        for sentence in sentences
    ]

    word_lengths = [
        len(word)
        for word in words
    ]

    # Sentence-level statistics
    if len(sentence_lengths) >= 2:

        sentence_mean = np.mean(
            sentence_lengths
        )

        sentence_std = np.std(
            sentence_lengths,
            ddof=1
        )

        sentence_cv = (
            sentence_std /
            sentence_mean
            if sentence_mean > 0
            else 0
        )

    else:

        sentence_mean = 0
        sentence_std = 0
        sentence_cv = 0

    # Word-level statistics
    if len(word_lengths) >= 2:

        word_mean = np.mean(
            word_lengths
        )

        word_std = np.std(
            word_lengths,
            ddof=1
        )

        word_cv = (
            word_std /
            word_mean
            if word_mean > 0
            else 0
        )

    else:

        word_mean = 0
        word_std = 0
        word_cv = 0

    # Combined burstiness score
    combined = (
        sentence_cv +
        word_cv
    ) / 2

    return {
        "sentence_length_mean":
            sentence_mean,

        "sentence_length_std":
            sentence_std,

        "sentence_burstiness":
            sentence_cv,

        "word_length_mean":
            word_mean,

        "word_length_std":
            word_std,

        "word_burstiness":
            word_cv,

        "combined_burstiness":
            combined
    }


# ============================================================
# EXTRACT
# ============================================================

print("\nCalculating burstiness...")

features = []

for i, text in enumerate(
    sample["text"]
):

    features.append(
        extract_burstiness(text)
    )

    if (i + 1) % 1000 == 0:

        print(
            f"Processed {i + 1}/{len(sample)}"
        )


feature_df = pd.DataFrame(
    features
)

result = pd.concat(
    [
        sample[
            ["id", "source", "label"]
        ].reset_index(drop=True),

        feature_df
    ],
    axis=1
)


# ============================================================
# STATISTICS
# ============================================================

feature_columns = [
    "sentence_burstiness",
    "word_burstiness",
    "combined_burstiness"
]

print("\n========================================")
print("BURSTINESS RESULTS")
print("========================================")

for feature in feature_columns:

    human_values = result.loc[
        result["source"] == "human",
        feature
    ].dropna()

    ai_values = result.loc[
        result["source"] == "ai",
        feature
    ].dropna()

    human_mean = human_values.mean()
    ai_mean = ai_values.mean()

    human_median = human_values.median()
    ai_median = ai_values.median()

    ks_stat, p_value = ks_2samp(
        human_values,
        ai_values
    )

    print(
        f"\n{feature}"
    )

    print(
        f"Human mean   : {human_mean:.4f}"
    )

    print(
        f"AI mean      : {ai_mean:.4f}"
    )

    print(
        f"Human median : {human_median:.4f}"
    )

    print(
        f"AI median    : {ai_median:.4f}"
    )

    print(
        f"KS statistic : {ks_stat:.4f}"
    )

    print(
        f"p-value      : {p_value:.6e}"
    )


# ============================================================
# SUMMARY TABLE
# ============================================================

summary_rows = []

for feature in feature_columns:

    human_values = result.loc[
        result["source"] == "human",
        feature
    ]

    ai_values = result.loc[
        result["source"] == "ai",
        feature
    ]

    ks_stat, p_value = ks_2samp(
        human_values,
        ai_values
    )

    summary_rows.append({

        "feature": feature,

        "human_mean":
            human_values.mean(),

        "ai_mean":
            ai_values.mean(),

        "human_median":
            human_values.median(),

        "ai_median":
            ai_values.median(),

        "ks_statistic":
            ks_stat,

        "p_value":
            p_value
    })


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# SAVE
# ============================================================

feature_path = (
    RESULTS_DIR /
    "burstiness_features_10k.csv"
)

summary_path = (
    RESULTS_DIR /
    "burstiness_summary.csv"
)

result.to_csv(
    feature_path,
    index=False
)

summary.to_csv(
    summary_path,
    index=False
)

print("\nSaved:")
print(feature_path)
print(summary_path)