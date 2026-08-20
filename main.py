from datasets import load_dataset

print("Loading dataset...")

dataset = load_dataset(
    "artem9k/ai-text-detection-pile",
    split="train"
)

print("\nDataset loaded.")
print("Total rows:", len(dataset))


# --------------------------------------------------
# Find the first AI record using binary search
# --------------------------------------------------

left = 0
right = len(dataset) - 1

while left < right:
    mid = (left + right) // 2

    source = dataset[mid]["source"]

    if source == "ai":
        right = mid
    else:
        left = mid + 1

first_ai_index = left

print("\n=== SOURCE BOUNDARY ===")
print("First AI index:", first_ai_index)
print("Previous index:", first_ai_index - 1)

print(
    "Previous source:",
    dataset[first_ai_index - 1]["source"]
)

print(
    "First AI source:",
    dataset[first_ai_index]["source"]
)


# --------------------------------------------------
# Count each source
# --------------------------------------------------

human_count = first_ai_index
ai_count = len(dataset) - first_ai_index

print("\n=== DATASET CLASS DISTRIBUTION ===")
print("Human:", human_count)
print("AI:", ai_count)
print("Total:", len(dataset))

print(
    "Human percentage:",
    round(human_count / len(dataset) * 100, 2),
    "%"
)

print(
    "AI percentage:",
    round(ai_count / len(dataset) * 100, 2),
    "%"
)


# --------------------------------------------------
# Inspect records around the boundary
# --------------------------------------------------

print("\n=== RECORDS AROUND TRANSITION ===")

start = max(0, first_ai_index - 3)
end = min(len(dataset), first_ai_index + 3)

for i in range(start, end):
    row = dataset[i]

    print(
        f"\nIndex: {i}"
        f"\nSource: {row['source']}"
        f"\nID: {row['id']}"
        f"\nText length: {len(row['text'])}"
    )