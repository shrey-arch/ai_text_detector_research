import math
import pandas as pd
import numpy as np
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

SEED = 42

DATA_PATH = Path(
    "data/length_controlled_sample.csv"
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_NAME = "distilgpt2"

SAMPLES_PER_CLASS = 5000

MAX_LENGTH = 512


# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Total rows:", len(df))


# Balanced sample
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

print("\nPerplexity sample:")
print(sample["source"].value_counts())


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nDevice:", device)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
)

model.to(device)

model.eval()

# GPT-style models may not have a padding token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Model loaded.")


# ============================================================
# PERPLEXITY FUNCTION
# ============================================================

def calculate_perplexity(text):

    text = str(text)

    if not text.strip():
        return np.nan

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    input_ids = encoded[
        "input_ids"
    ].to(device)

    attention_mask = encoded[
        "attention_mask"
    ].to(device)

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids
        )

        loss = outputs.loss

    perplexity = torch.exp(
        loss
    ).item()

    return perplexity


# ============================================================
# CALCULATE
# ============================================================

print("\nCalculating perplexity...")

perplexities = []

for i, text in enumerate(
    tqdm(
        sample["text"],
        total=len(sample)
    )
):

    try:

        value = calculate_perplexity(
            text
        )

    except Exception as e:

        print(
            f"\nError at row {i}: {e}"
        )

        value = np.nan

    perplexities.append(value)


sample["perplexity"] = perplexities


# ============================================================
# RESULTS
# ============================================================

print("\n========================================")
print("PERPLEXITY RESULTS")
print("========================================")

summary = (
    sample
    .groupby("source")["perplexity"]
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

print(summary)


# ============================================================
# MEANS / MEDIANS
# ============================================================

print("\n=== MEAN / MEDIAN ===")

for source in ["human", "ai"]:

    values = sample.loc[
        sample["source"] == source,
        "perplexity"
    ].dropna()

    print(
        f"{source.upper():<8} "
        f"mean={values.mean():.3f} "
        f"median={values.median():.3f}"
    )


# ============================================================
# SAVE
# ============================================================

output_path = (
    RESULTS_DIR /
    "perplexity_features_10k.csv"
)

sample[
    [
        "id",
        "source",
        "label",
        "perplexity"
    ]
].to_csv(
    output_path,
    index=False
)

summary_path = (
    RESULTS_DIR /
    "perplexity_summary.csv"
)

summary.to_csv(
    summary_path
)

print("\nSaved:")
print(output_path)
print(summary_path)