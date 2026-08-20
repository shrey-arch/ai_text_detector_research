from datasets import load_dataset
import pandas as pd
import numpy as np

print("Loading dataset...")

dataset = load_dataset(
    "artem9k/ai-text-detection-pile",
    split="train"
)

df = dataset.to_pandas()

print("\n========================================")
print("DATASET METADATA INSPECTION")
print("========================================")

print("\nColumns:")
print(df.columns.tolist())

print("\nSource distribution:")
print(df["source"].value_counts())

print("\nSource values:")
print(df["source"].unique())


# --------------------------------------------------
# AI records
# --------------------------------------------------

ai = df[df["source"] == "ai"].copy()

print("\nAI records:", len(ai))

print("\nAI ID statistics:")
print(ai["id"].describe())

print("\nFirst 30 AI IDs:")
print(
    ai["id"].head(30).to_string(index=False)
)

print("\nLast 30 AI IDs:")
print(
    ai["id"].tail(30).to_string(index=False)
)


# --------------------------------------------------
# IDs around AI boundary
# --------------------------------------------------

print("\n========================================")
print("AI ID / INDEX RELATIONSHIP")
print("========================================")

for index in [
    1028146,
    1028147,
    1100000,
    1200000,
    1300000,
    1390000
]:

    row = df.iloc[index]

    print(
        f"Index={index} | "
        f"Source={row['source']} | "
        f"ID={row['id']}"
    )


# --------------------------------------------------
# Check ID continuity
# --------------------------------------------------

ai_ids = pd.to_numeric(
    ai["id"],
    errors="coerce"
)

print("\nAI ID range:")
print("Minimum:", ai_ids.min())
print("Maximum:", ai_ids.max())

print("\nMissing IDs:", ai_ids.isna().sum())

# Differences between consecutive IDs
sorted_ids = np.sort(
    ai_ids.dropna().astype(np.int64)
)

differences = np.diff(sorted_ids)

print("\nID difference statistics:")
print(
    pd.Series(differences).describe()
)

print(
    "\nNumber of consecutive ID differences != 1:",
    np.sum(differences != 1)
)


# --------------------------------------------------
# Save metadata sample
# --------------------------------------------------

output = "results/ai_metadata_sample.csv"

ai[
    ["id", "source", "text"]
].head(10000).to_csv(
    output,
    index=False
)

print("\nSaved:", output)