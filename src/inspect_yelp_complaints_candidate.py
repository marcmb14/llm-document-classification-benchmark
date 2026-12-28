import re

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "Yelp/yelp_review_full"
RANDOM_STATE = 42


def word_count(text: str) -> int:
    return len(str(text).split())


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)

    # Només utilitzem train per estudiar el candidat
    df = pd.DataFrame(dataset["train"])

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)

    print(f"Total train rows: {len(df)}")

    # label = 0 correspon a 1 estrella
    complaints = df[df["label"] == 0].copy()

    print(f"1-star rows: {len(complaints)}")

    complaints["word_count"] = (
        complaints["text"]
        .astype(str)
        .apply(word_count)
    )

    complaints["normalized_text"] = (
        complaints["text"]
        .astype(str)
        .apply(normalize_text)
    )

    print("\n" + "=" * 80)
    print("LENGTH STATISTICS")
    print("=" * 80)

    print(complaints["word_count"].describe())

    print("\nCounts above minimum word thresholds:")

    for threshold in [20, 30, 40, 50, 80, 100, 150, 200]:
        count = (complaints["word_count"] >= threshold).sum()
        percentage = count / len(complaints) * 100

        print(
            f">= {threshold:3d} words: "
            f"{count:6d} ({percentage:.2f}%)"
        )

    print("\n" + "=" * 80)
    print("DUPLICATE ANALYSIS")
    print("=" * 80)

    exact_duplicates = complaints["text"].duplicated().sum()

    normalized_duplicates = (
        complaints["normalized_text"]
        .duplicated()
        .sum()
    )

    print(f"Exact duplicates: {exact_duplicates}")
    print(f"Normalized duplicates: {normalized_duplicates}")

    print("\n" + "=" * 80)
    print("RANDOM 1-STAR EXAMPLES")
    print("=" * 80)

    sample = complaints.sample(
        n=20,
        random_state=RANDOM_STATE,
    )

    for _, row in sample.iterrows():
        print("\n" + "-" * 80)
        print(f"Words: {row['word_count']}")
        print(row["text"])


if __name__ == "__main__":
    main()