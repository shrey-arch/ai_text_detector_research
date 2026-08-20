import re
import math
import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter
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
# TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z]+\b",
        str(text).lower()
    )


# ============================================================
# ENTROPY
# ============================================================

def shannon_entropy(items):

    if not items:
        return 0.0

    counts = Counter(items)

    total = len(items)

    probabilities = np.array(
        list(counts.values()),
        dtype=float
    ) / total

    return float(
        -np.sum(
            probabilities *
            np.log2(probabilities)
        )
    )


def conditional_entropy_bigrams(words):

    if len(words) < 2:
        return 0.0

    bigrams = list(
        zip(words[:-1], words[1:])
    )

    bigram_counts = Counter(bigrams)
    first_counts = Counter(words[:-1])

    total = len(bigrams)

    entropy = 0.0

    for (w1, w2), count in bigram_counts.items():

        probability = count / total

        conditional_probability = (
            count /
            first_counts[w1]
        )

        entropy -= (
            probability *
            math.log2(
                conditional_probability
            )
        )

    return entropy


def extract_entropy_features(text):

    words = tokenize(text)

    if not words:
        return {
            "word_entropy": 0,
            "normalized_word_entropy": 0,
            "bigram_entropy": 0,
            "pos_entropy": 0
        }

    # --------------------------------------------------------
    # WORD ENTROPY
    # --------------------------------------------------------

    word_entropy = shannon_entropy(
        words
    )

    vocabulary_size = len(
        set(words)
    )

    total_words = len(words)

    # Maximum possible entropy for
    # this vocabulary size
    max_entropy = (
        math.log2(vocabulary_size)
        if vocabulary_size > 1
        else 1
    )

    normalized_word_entropy = (
        word_entropy / max_entropy
        if max_entropy > 0
        else 0
    )

    # --------------------------------------------------------
    # BIGRAM ENTROPY
    # --------------------------------------------------------

    bigrams = list(
        zip(words[:-1], words[1:])
    )

    bigram_entropy = shannon_entropy(
        bigrams
    )

    # --------------------------------------------------------
    # POS ENTROPY
    #
    # Lightweight POS approximation based
    # on common word classes.
    # We use word suffix/pattern categories
    # so this step stays fast.
    # --------------------------------------------------------

    pos_categories = []

    for word in words:

        if word.endswith(
            ("ing", "ed")
        ):
            category = "verb_like"

        elif word.endswith(
            ("ly",)
        ):
            category = "adverb_like"

        elif word.endswith(
            ("ous", "ful", "able", "ive", "al")
        ):
            category = "adjective_like"

        elif word in {
            "the", "a", "an"
        }:
            category = "determiner"

        elif word in {
            "and", "or", "but", "so",
            "yet", "nor"
        }:
            category = "conjunction"

        elif word in {
            "he", "she", "it", "they",
            "we", "you", "i", "me",
            "him", "her", "us", "them"
        }:
            category = "pronoun"

        else:
            category = "other"

        pos_categories.append(
            category
        )

    pos_entropy = shannon_entropy(
        pos_categories
    )

    return {
        "word_entropy":
            word_entropy,

        "normalized_word_entropy":
            normalized_word_entropy,

        "bigram_entropy":
            bigram_entropy,

        "pos_entropy":
            pos_entropy
    }


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nCalculating entropy...")

features = []

for i, text in enumerate(
    sample["text"]
):

    features.append(
        extract_entropy_features(
            text
        )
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
    "word_entropy",
    "normalized_word_entropy",
    "bigram_entropy",
    "pos_entropy"
]

print("\n========================================")
print("ENTROPY RESULTS")
print("========================================")

summary_rows = []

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

    summary_rows.append({

        "feature": feature,

        "human_mean":
            human_mean,

        "ai_mean":
            ai_mean,

        "human_median":
            human_median,

        "ai_median":
            ai_median,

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
    "entropy_features_10k.csv"
)

summary_path = (
    RESULTS_DIR /
    "entropy_summary.csv"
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

print("\n========================================")
print("PHASE 2 COMPLETE AFTER THIS RUN")
print("========================================")