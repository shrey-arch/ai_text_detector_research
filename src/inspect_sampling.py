from datasets import load_dataset
import pandas as pd
import numpy as np

RANDOM_SEED = 42
SAMPLE_SIZE = 10_000

print("Loading dataset...")

dataset = load_dataset(
    "artem9k/ai-text-detection-pile",
    split="train"
)

print("Dataset loaded.")


# --------------------------------------------------
# Get human and AI indices
# --------------------------------------------------

human_indices = []
ai_indices = []

for i, source in enumerate(dataset["source"]):
    if source == "human":
        human_indices.append(i)
    elif source == "ai":
        ai_indices.append(i)

print("\nAvailable data:")
print("Human:", len(human_indices))
print("AI:", len(ai_indices))


# --------------------------------------------------
# Random sampling
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

human_sample_indices = rng.choice(
    human_indices,
    size=SAMPLE_SIZE,
    replace=False
)

ai_sample_indices = rng.choice(
    ai_indices,
    size=SAMPLE_SIZE,
    replace=False
)


# --------------------------------------------------
# Convert to pandas
# --------------------------------------------------

human_df = dataset.select(
    human_sample_indices.tolist()
).to_pandas()

ai_df = dataset.select(
    ai_sample_indices.tolist()
).to_pandas()

human_df["label"] = 0
ai_df["label"] = 1

df = pd.concat(
    [human_df, ai_df],
    ignore_index=True
)


# --------------------------------------------------
# Basic text statistics
# --------------------------------------------------

df["char_length"] = df["text"].str.len()

df["word_length"] = (
    df["text"]
    .str.split()
    .str.len()
)

df["sentence_count"] = (
    df["text"]
    .str.count(r"[.!?]")
    .clip(lower=1)
)


# --------------------------------------------------
# Summary statistics
# --------------------------------------------------

print("\n==============================")
print("TEXT LENGTH ANALYSIS")
print("==============================")

summary = df.groupby("source")[
    ["char_length", "word_length", "sentence_count"]
].describe()

print(summary)


# --------------------------------------------------
# Median comparison
# --------------------------------------------------

print("\n==============================")
print("MEDIAN VALUES")
print("==============================")

median_stats = df.groupby("source")[
    ["char_length", "word_length", "sentence_count"]
].median()

print(median_stats)


# --------------------------------------------------
# Save sample
# --------------------------------------------------

output_path = "data/random_sample_20k.csv"

df.to_csv(
    output_path,
    index=False
)

print("\nSaved:", output_path)
print("Rows:", len(df))