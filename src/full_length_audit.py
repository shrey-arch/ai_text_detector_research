from datasets import load_dataset
import numpy as np
import pandas as pd

print("Loading dataset...")

dataset = load_dataset(
    "artem9k/ai-text-detection-pile",
    split="train"
)

print("Dataset loaded.")

# --------------------------------------------------
# Calculate word counts for ALL texts
# --------------------------------------------------

print("\nCalculating word counts...")

word_counts = np.array([
    len(str(text).split())
    for text in dataset["text"]
], dtype=np.int32)

sources = np.array(dataset["source"])

human_counts = word_counts[sources == "human"]
ai_counts = word_counts[sources == "ai"]

# --------------------------------------------------
# Basic statistics
# --------------------------------------------------

print("\n========================================")
print("FULL DATASET LENGTH AUDIT")
print("========================================")

print("\nHuman texts:", len(human_counts))
print("AI texts:", len(ai_counts))

print("\n=== HUMAN ===")
print(pd.Series(human_counts).describe(
    percentiles=[.01, .05, .10, .25, .50, .75, .90, .95, .99]
))

print("\n=== AI ===")
print(pd.Series(ai_counts).describe(
    percentiles=[.01, .05, .10, .25, .50, .75, .90, .95, .99]
))

# --------------------------------------------------
# Maximum values
# --------------------------------------------------

print("\n=== MAXIMUM WORD COUNTS ===")

print("Human maximum:", human_counts.max())
print("AI maximum:", ai_counts.max())

# --------------------------------------------------
# Counts above important thresholds
# --------------------------------------------------

thresholds = [100, 200, 300, 500, 750, 900, 1000, 1100, 1500, 2000, 5000]

print("\n=== TEXTS ABOVE LENGTH THRESHOLDS ===")

for threshold in thresholds:

    human_n = np.sum(human_counts > threshold)
    ai_n = np.sum(ai_counts > threshold)

    print(
        f">{threshold:>4} words | "
        f"Human: {human_n:>8} | "
        f"AI: {ai_n:>8}"
    )

# --------------------------------------------------
# AI texts around the upper boundary
# --------------------------------------------------

print("\n=== AI LENGTH DISTRIBUTION NEAR UPPER END ===")

for lower, upper in [
    (750, 800),
    (800, 850),
    (850, 900),
    (900, 950),
    (950, 1000),
    (1000, 1050),
    (1050, 1100)
]:

    count = np.sum(
        (ai_counts > lower) &
        (ai_counts <= upper)
    )

    print(
        f"{lower}-{upper} words: {count}"
    )

# --------------------------------------------------
# Save summary
# --------------------------------------------------

summary = pd.DataFrame({
    "source": ["human", "ai"],
    "count": [len(human_counts), len(ai_counts)],
    "mean_words": [
        human_counts.mean(),
        ai_counts.mean()
    ],
    "median_words": [
        np.median(human_counts),
        np.median(ai_counts)
    ],
    "max_words": [
        human_counts.max(),
        ai_counts.max()
    ]
})

summary.to_csv(
    "results/full_length_summary.csv",
    index=False
)

print("\nSaved: results/full_length_summary.csv")