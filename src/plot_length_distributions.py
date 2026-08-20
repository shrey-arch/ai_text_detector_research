from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt

print("Loading saved sample...")

df = pd.read_csv("data/random_sample_20k.csv")

# Remove completely empty texts for this analysis
df = df[df["word_length"] > 0].copy()

print("Rows after removing empty texts:", len(df))

# --------------------------------------------------
# Plot 1: Word-count distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    df[df["source"] == "human"]["word_length"],
    bins=50,
    alpha=0.6,
    label="Human"
)

plt.hist(
    df[df["source"] == "ai"]["word_length"],
    bins=50,
    alpha=0.6,
    label="AI"
)

plt.xlabel("Number of Words")
plt.ylabel("Number of Texts")
plt.title("Human vs AI Text Length Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/word_length_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# Plot 2: Log-scale word distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    df[df["source"] == "human"]["word_length"],
    bins=50,
    alpha=0.6,
    label="Human"
)

plt.hist(
    df[df["source"] == "ai"]["word_length"],
    bins=50,
    alpha=0.6,
    label="AI"
)

plt.xscale("log")

plt.xlabel("Number of Words (log scale)")
plt.ylabel("Number of Texts")
plt.title("Human vs AI Text Length Distribution — Log Scale")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/word_length_distribution_log.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n=== LENGTH SUMMARY ===")

print(
    df.groupby("source")["word_length"]
    .describe()
)

print("\nPlots saved to results/")