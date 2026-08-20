import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

df = pd.read_csv("data/random_sample_20k.csv")

# Remove empty texts
df = df[df["word_length"] > 0].copy()

human = df.loc[df["source"] == "human", "word_length"]
ai = df.loc[df["source"] == "ai", "word_length"]


print("========================================")
print("TEXT LENGTH BIAS ANALYSIS")
print("========================================")

# --------------------------------------------------
# KS test
# --------------------------------------------------

ks_stat, p_value = ks_2samp(human, ai)

print("\n=== KOLMOGOROV-SMIRNOV TEST ===")
print("KS statistic:", round(ks_stat, 4))
print("p-value:", p_value)

# --------------------------------------------------
# Percentiles
# --------------------------------------------------

percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]

print("\n=== WORD COUNT PERCENTILES ===")

for p in percentiles:
    h = np.percentile(human, p)
    a = np.percentile(ai, p)

    print(
        f"{p:>2}th percentile | "
        f"Human: {h:>8.1f} | "
        f"AI: {a:>8.1f}"
    )

# --------------------------------------------------
# Cohen-style standardized mean difference
# --------------------------------------------------

human_mean = human.mean()
ai_mean = ai.mean()

human_std = human.std()
ai_std = ai.std()

pooled_std = np.sqrt(
    (human_std**2 + ai_std**2) / 2
)

effect_size = (
    (ai_mean - human_mean) / pooled_std
)

print("\n=== STANDARDIZED DIFFERENCE ===")
print("Human mean:", round(human_mean, 2))
print("AI mean:", round(ai_mean, 2))
print("Standardized difference:", round(effect_size, 4))

# --------------------------------------------------
# Useful length ranges
# --------------------------------------------------

print("\n=== PRACTICAL LENGTH RANGES ===")

bins = [1, 100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000, float("inf")]

labels = [
    "1-100",
    "101-200",
    "201-300",
    "301-400",
    "401-500",
    "501-750",
    "751-1000",
    "1001-1500",
    "1501-2000",
    "2001-3000",
    "3001-5000",
    "5001-10000",
    "10000+"
]

df["length_bin"] = pd.cut(
    df["word_length"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

distribution = pd.crosstab(
    df["length_bin"],
    df["source"]
)

print(distribution)