import re
import random
import pandas as pd

from pathlib import Path
from nltk.corpus import wordnet
import nltk


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path("data/length_controlled_sample.csv")
OUTPUT_FILE = Path("data/humanization_dataset.csv")

RANDOM_SEED = 42

# Number of AI texts to use
N_TEXTS = 1000

# Requested modification levels
EDIT_LEVELS = [
    0.00,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50
]

random.seed(RANDOM_SEED)


# ============================================================
# NLTK SETUP
# ============================================================

print("Checking WordNet...")

try:
    wordnet.synsets("test")

except LookupError:

    print("Downloading WordNet...")

    nltk.download(
        "wordnet"
    )

    nltk.download(
        "omw-1.4"
    )


# ============================================================
# TOKENIZATION
# ============================================================

# Keep punctuation separate while preserving original structure.

TOKEN_PATTERN = re.compile(
    r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b"
)


def get_words(text):
    """
    Return word matches and their positions.
    """

    return list(
        TOKEN_PATTERN.finditer(text)
    )


# ============================================================
# SYNONYM FINDER
# ============================================================

def get_synonyms(word):

    candidates = set()

    try:

        synsets = wordnet.synsets(
            word
        )

        for synset in synsets:

            for lemma in synset.lemmas():

                candidate = (
                    lemma.name()
                    .replace("_", " ")
                    .lower()
                )

                # Only single-word replacements
                if (
                    " " not in candidate
                    and
                    candidate.isalpha()
                    and
                    candidate.lower() != word.lower()
                ):
                    candidates.add(candidate)

    except Exception:
        pass

    return list(candidates)


# ============================================================
# FIND REPLACEMENT
# ============================================================

def choose_replacement(word):

    candidates = get_synonyms(
        word
    )

    if not candidates:
        return None

    # Prefer replacements with similar length.
    candidates.sort(
        key=lambda x:
        abs(len(x) - len(word))
    )

    # Choose randomly among the closest few.
    top = candidates[:5]

    replacement = random.choice(
        top
    )

    # Preserve capitalization.
    if word.isupper():

        replacement = (
            replacement.upper()
        )

    elif word[0].isupper():

        replacement = (
            replacement.capitalize()
        )

    return replacement


# ============================================================
# MODIFY TEXT
# ============================================================

def humanize_text(
    text,
    target_fraction
):

    matches = get_words(text)

    if not matches:

        return text, 0, 0.0

    # Number of words to attempt to modify.
    target_changes = int(
        len(matches) *
        target_fraction
    )

    if target_changes == 0:

        return text, 0, 0.0

    # Shuffle candidate positions.
    indices = list(
        range(len(matches))
    )

    random.shuffle(
        indices
    )

    replacements = {}

    changed = 0

    for idx in indices:

        if changed >= target_changes:
            break

        match = matches[idx]

        word = match.group()

        # Avoid very short/common function words.
        if len(word) < 4:
            continue

        # Avoid changing words containing digits.
        if any(
            char.isdigit()
            for char in word
        ):
            continue

        replacement = (
            choose_replacement(
                word
            )
        )

        if replacement is None:
            continue

        # Don't use identical replacement.
        if replacement.lower() == word.lower():
            continue

        replacements[idx] = replacement

        changed += 1

    # Reconstruct text from right to left.
    modified = text

    for idx in sorted(
        replacements.keys(),
        reverse=True
    ):

        match = matches[idx]

        modified = (
            modified[:match.start()]
            +
            replacements[idx]
            +
            modified[match.end():]
        )

    actual_fraction = (
        changed /
        len(matches)
    )

    return (
        modified,
        changed,
        actual_fraction
    )


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    INPUT_FILE
)

print(
    "Total rows:",
    len(df)
)

print(
    "AI rows:",
    (df["source"] == "ai").sum()
)


# ============================================================
# SELECT AI TEXTS
# ============================================================

ai_df = df[
    df["source"] == "ai"
].copy()


# Remove empty texts.

ai_df = ai_df[
    ai_df["text"]
    .fillna("")
    .str.strip()
    .str.len()
    > 0
]


# Require at least 100 words.

ai_df["word_count"] = (
    ai_df["text"]
    .str.findall(
        TOKEN_PATTERN
    )
    .str.len()
)

ai_df = ai_df[
    ai_df["word_count"] >= 100
]


if len(ai_df) < N_TEXTS:

    N_TEXTS = len(ai_df)


ai_df = ai_df.sample(
    n=N_TEXTS,
    random_state=RANDOM_SEED
)


print(
    "\nSelected AI texts:",
    len(ai_df)
)


# ============================================================
# GENERATE HUMANIZATION LEVELS
# ============================================================

records = []

total = len(ai_df)

print(
    "\nGenerating humanization levels..."
)

for counter, (_, row) in enumerate(
    ai_df.iterrows(),
    start=1
):

    original_text = row["text"]

    original_words = len(
        get_words(
            original_text
        )
    )

    for level in EDIT_LEVELS:

        if level == 0:

            modified_text = (
                original_text
            )

            changed_words = 0

            actual_fraction = 0.0

        else:

            modified_text, changed_words, actual_fraction = (
                humanize_text(
                    original_text,
                    level
                )
            )

        modified_words = len(
            get_words(
                modified_text
            )
        )

        records.append({

            "original_id":
                row["id"],

            "humanization_level":
                level,

            "original_text":
                original_text,

            "modified_text":
                modified_text,

            "words_original":
                original_words,

            "words_modified":
                modified_words,

            "words_changed":
                changed_words,

            "actual_edit_percentage":
                actual_fraction * 100
        })

    if counter % 100 == 0:

        print(
            f"Processed "
            f"{counter}/{total}"
        )


# ============================================================
# SAVE
# ============================================================

result = pd.DataFrame(
    records
)


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n========================================")
print("HUMANIZATION DATASET CREATED")
print("========================================")

print(
    "Rows:",
    len(result)
)

print(
    "Original texts:",
    result["original_id"].nunique()
)

print(
    "Expected:",
    N_TEXTS
)

print(
    "\nRequested vs actual edit levels:"
)

report = (
    result
    .groupby(
        "humanization_level"
    )
    .agg(
        texts=("original_id", "count"),
        mean_actual_edit=(
            "actual_edit_percentage",
            "mean"
        ),
        median_actual_edit=(
            "actual_edit_percentage",
            "median"
        ),
        mean_changed_words=(
            "words_changed",
            "mean"
        )
    )
    .reset_index()
)

print(
    report.to_string(
        index=False
    )
)


print(
    "\nSaved:",
    OUTPUT_FILE
)