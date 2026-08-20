from datasets import load_dataset
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
N_PER_CLASS = 20_000
MIN_WORDS = 50
MAX_WORDS = 1024

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

dataset = load_dataset(
    "artem9k/ai-text-detection-pile",
    split="train"
)

print("Dataset loaded.")
print("Total rows:", len(dataset))


# ============================================================
# CALCULATE WORD COUNTS
# ============================================================

print("\nCalculating word counts...")

word_counts = np.array(
    [len(str(text).split()) for text in dataset["text"]],
    dtype=np.int32
)

sources = np.array(dataset["source"])

human_indices = np.where(
    (sources == "human") &
    (word_counts >= MIN_WORDS) &
    (word_counts <= MAX_WORDS)
)[0]

ai_indices = np.where(
    (sources == "ai") &
    (word_counts >= MIN_WORDS) &
    (word_counts <= MAX_WORDS)
)[0]

print("\nEligible texts:")
print("Human:", len(human_indices))
print("AI:", len(ai_indices))


# ============================================================
# NATURAL DISTRIBUTION DATASET
# ============================================================

print("\nCreating natural-distribution dataset...")

natural_human_indices = rng.choice(
    human_indices,
    size=N_PER_CLASS,
    replace=False
)

natural_ai_indices = rng.choice(
    ai_indices,
    size=N_PER_CLASS,
    replace=False
)

natural_indices = np.concatenate(
    [natural_human_indices, natural_ai_indices]
)

natural_df = dataset.select(
    natural_indices.tolist()
).to_pandas()

natural_df["label"] = (
    natural_df["source"] == "ai"
).astype(int)

natural_df["word_count"] = (
    natural_df["text"]
    .astype(str)
    .str.split()
    .str.len()
)

# Shuffle
natural_df = natural_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

natural_path = OUTPUT_DIR / "natural_sample_40k.csv"

natural_df.to_csv(
    natural_path,
    index=False
)

print("Saved:", natural_path)


# ============================================================
# LENGTH-CONTROLLED DATASET
# ============================================================

print("\nCreating length-controlled dataset...")

# We use AI word-count quantiles as the target distribution.
# Ten bins give us reasonably fine length matching.

ai_lengths = word_counts[ai_indices]

quantile_edges = np.quantile(
    ai_lengths,
    np.linspace(0, 1, 11)
)

# Remove duplicate edges
quantile_edges = np.unique(
    quantile_edges
)

print("\nAI quantile boundaries:")
print(quantile_edges)


# Assign each eligible AI text to a quantile bin
ai_bins = np.digitize(
    ai_lengths,
    quantile_edges[1:-1],
    right=True
)

controlled_ai = []
controlled_human = []

n_bins = len(quantile_edges) - 1

for bin_id in range(n_bins):

    ai_candidates = ai_indices[
        ai_bins == bin_id
    ]

    # Human candidates within the same word-count range
    lower = quantile_edges[bin_id]
    upper = quantile_edges[bin_id + 1]

    human_candidates = human_indices[
        (word_counts[human_indices] >= lower) &
        (word_counts[human_indices] <= upper)
    ]

    # Target equal number per bin
    target_per_bin = N_PER_CLASS // n_bins

    ai_take = min(
        target_per_bin,
        len(ai_candidates)
    )

    human_take = min(
        target_per_bin,
        len(human_candidates)
    )

    # We need equal numbers in each bin
    take = min(
        ai_take,
        human_take
    )

    if take == 0:
        continue

    selected_ai = rng.choice(
        ai_candidates,
        size=take,
        replace=False
    )

    selected_human = rng.choice(
        human_candidates,
        size=take,
        replace=False
    )

    controlled_ai.extend(
        selected_ai.tolist()
    )

    controlled_human.extend(
        selected_human.tolist()
    )


# ============================================================
# CREATE CONTROLLED DATAFRAME
# ============================================================

controlled_indices = np.array(
    controlled_human + controlled_ai
)

controlled_df = dataset.select(
    controlled_indices.tolist()
).to_pandas()

controlled_df["label"] = (
    controlled_df["source"] == "ai"
).astype(int)

controlled_df["word_count"] = (
    controlled_df["text"]
    .astype(str)
    .str.split()
    .str.len()
)

controlled_df = controlled_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

controlled_path = (
    OUTPUT_DIR /
    "length_controlled_sample.csv"
)

controlled_df.to_csv(
    controlled_path,
    index=False
)


# ============================================================
# REPORT
# ============================================================

print("\n========================================")
print("FINAL DATASET REPORT")
print("========================================")

print("\nNatural dataset:")
print(natural_df["source"].value_counts())
print("Total:", len(natural_df))

print("\nControlled dataset:")
print(controlled_df["source"].value_counts())
print("Total:", len(controlled_df))


print("\n=== WORD COUNT STATISTICS ===")

for name, df in [
    ("Natural", natural_df),
    ("Controlled", controlled_df)
]:

    print(f"\n{name}")

    print(
        df.groupby("source")["word_count"]
        .describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90
            ]
        )
    )


# ============================================================
# SAMPLING REPORT FILE
# ============================================================

report = []

for dataset_name, df in [
    ("natural", natural_df),
    ("length_controlled", controlled_df)
]:

    for source in ["human", "ai"]:

        subset = df[
            df["source"] == source
        ]["word_count"]

        report.append({
            "dataset": dataset_name,
            "source": source,
            "count": len(subset),
            "mean_words": subset.mean(),
            "median_words": subset.median(),
            "std_words": subset.std(),
            "min_words": subset.min(),
            "max_words": subset.max()
        })

report_df = pd.DataFrame(report)

report_path = (
    OUTPUT_DIR /
    "sampling_report.csv"
)

report_df.to_csv(
    report_path,
    index=False
)

print("\nSaved:")
print(natural_path)
print(controlled_path)
print(report_path)

print("\nDone.")