import pandas as pd
import numpy as np
import spacy
import re

from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

INPUT_FILE = (
    DATA_DIR / "humanization_dataset.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR /
    "humanization_linguistic_results.csv"
)


# ============================================================
# LOAD SPACY
# ============================================================

print("Loading spaCy...")

nlp = spacy.load(
    "en_core_web_sm"
)

print("spaCy loaded.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(text):

    doc = nlp(text)

    tokens = [
        token for token in doc
        if not token.is_space
    ]

    words = [
        token for token in tokens
        if token.is_alpha
    ]

    if not words:

        return {
            feature: 0.0
            for feature in FEATURE_NAMES
        }

    word_count = len(words)

    # --------------------------------------------------------
    # Lexical
    # --------------------------------------------------------

    word_strings = [
        token.text.lower()
        for token in words
    ]

    unique_words = set(
        word_strings
    )

    type_token_ratio = (
        len(unique_words) /
        word_count
    )

    avg_word_length = np.mean(
        [
            len(word)
            for word in word_strings
        ]
    )

    word_lengths = np.array([
        len(word)
        for word in word_strings
    ])

    word_length_std = (
        np.std(word_lengths)
    )

    repetition_ratio = (
        1 -
        len(unique_words) /
        word_count
    )

    stopword_ratio = (
        sum(
            token.is_stop
            for token in words
        ) /
        word_count
    )

    punctuation_count = sum(
        token.is_punct
        for token in tokens
    )

    punctuation_density = (
        punctuation_count /
        max(word_count, 1)
    )

    comma_density = (
        sum(
            token.text == ","
            for token in tokens
        ) /
        max(word_count, 1)
    )

    question_density = (
        sum(
            token.text == "?"
            for token in tokens
        ) /
        max(word_count, 1)
    )

    exclamation_density = (
        sum(
            token.text == "!"
            for token in tokens
        ) /
        max(word_count, 1)
    )

    digit_density = (
        sum(
            any(
                char.isdigit()
                for char in token.text
            )
            for token in tokens
        ) /
        max(word_count, 1)
    )

    uppercase_density = (
        sum(
            token.text.isupper()
            for token in words
            if token.text
        ) /
        max(word_count, 1)
    )


    # --------------------------------------------------------
    # POS
    # --------------------------------------------------------

    def ratio(pos):

        return (
            sum(
                token.pos_ == pos
                for token in words
            ) /
            word_count
        )

    noun_ratio = ratio("NOUN")
    verb_ratio = ratio("VERB")
    adjective_ratio = ratio("ADJ")
    adverb_ratio = ratio("ADV")
    pronoun_ratio = ratio("PRON")
    determiner_ratio = ratio("DET")
    preposition_ratio = ratio("ADP")
    conjunction_ratio = ratio("CCONJ")
    auxiliary_ratio = ratio("AUX")
    proper_noun_ratio = ratio("PROPN")
    number_ratio = ratio("NUM")

    subordinator_ratio = (
        sum(
            token.dep_ == "mark"
            for token in words
        ) /
        word_count
    )


    # --------------------------------------------------------
    # Dependency
    # --------------------------------------------------------

    root_ratio = (
        sum(
            token.dep_ == "ROOT"
            for token in words
        ) /
        word_count
    )

    subject_ratio = (
        sum(
            token.dep_
            in {"nsubj", "nsubjpass"}
            for token in words
        ) /
        word_count
    )

    object_ratio = (
        sum(
            token.dep_
            in {"dobj", "obj", "pobj"}
            for token in words
        ) /
        word_count
    )

    modifier_ratio = (
        sum(
            token.dep_
            in {
                "amod",
                "advmod",
                "nmod",
                "compound"
            }
            for token in words
        ) /
        word_count
    )

    prepositional_modifier_ratio = (
        sum(
            token.dep_ == "prep"
            for token in words
        ) /
        word_count
    )


    # --------------------------------------------------------
    # Dependency depth
    # --------------------------------------------------------

    depths = []

    for token in words:

        depth = 0

        current = token

        while (
            current.head != current
            and depth < 100
        ):

            depth += 1

            current = current.head

        depths.append(depth)

    avg_dependency_depth = (
        np.mean(depths)
        if depths
        else 0
    )

    max_dependency_depth = (
        max(depths)
        if depths
        else 0
    )


    return {

        "type_token_ratio":
            type_token_ratio,

        "avg_word_length":
            avg_word_length,

        "word_length_std":
            word_length_std,

        "repetition_ratio":
            repetition_ratio,

        "stopword_ratio":
            stopword_ratio,

        "punctuation_density":
            punctuation_density,

        "comma_density":
            comma_density,

        "question_density":
            question_density,

        "exclamation_density":
            exclamation_density,

        "digit_density":
            digit_density,

        "uppercase_density":
            uppercase_density,

        "noun_ratio":
            noun_ratio,

        "verb_ratio":
            verb_ratio,

        "adjective_ratio":
            adjective_ratio,

        "adverb_ratio":
            adverb_ratio,

        "pronoun_ratio":
            pronoun_ratio,

        "determiner_ratio":
            determiner_ratio,

        "preposition_ratio":
            preposition_ratio,

        "conjunction_ratio":
            conjunction_ratio,

        "subordinator_ratio":
            subordinator_ratio,

        "auxiliary_ratio":
            auxiliary_ratio,

        "proper_noun_ratio":
            proper_noun_ratio,

        "number_ratio":
            number_ratio,

        "root_ratio":
            root_ratio,

        "subject_ratio":
            subject_ratio,

        "object_ratio":
            object_ratio,

        "modifier_ratio":
            modifier_ratio,

        "prepositional_modifier_ratio":
            prepositional_modifier_ratio,

        "avg_dependency_depth":
            avg_dependency_depth,

        "max_dependency_depth":
            max_dependency_depth
    }


# ============================================================
# FEATURE NAMES
# ============================================================

FEATURE_NAMES = [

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
    "max_dependency_depth"
]


# ============================================================
# LOAD HUMANIZATION DATA
# ============================================================

print("\nLoading humanization dataset...")

df = pd.read_csv(
    INPUT_FILE
)

print(
    "Rows:",
    len(df)
)


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting linguistic features...")

feature_rows = []

for i, text in enumerate(
    tqdm(
        df["modified_text"],
        total=len(df)
    )
):

    feature_rows.append(
        extract_features(
            str(text)
        )
    )


features = pd.DataFrame(
    feature_rows
)


# ============================================================
# COMBINE
# ============================================================

result = pd.concat(
    [
        df[
            [
                "original_id",
                "humanization_level",
                "actual_edit_percentage"
            ]
        ].reset_index(drop=True),

        features.reset_index(drop=True)
    ],
    axis=1
)


# ============================================================
# SAVE
# ============================================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("LINGUISTIC HUMANIZATION FEATURES")
print("========================================")

print(
    result.groupby(
        "humanization_level"
    )[
        [
            "type_token_ratio",
            "repetition_ratio",
            "avg_word_length",
            "avg_dependency_depth"
        ]
    ]
    .mean()
    .to_string()
)

print(
    "\nSaved:",
    OUTPUT_FILE
)

print(
    "\nPhase 6 Step 3A complete."
)