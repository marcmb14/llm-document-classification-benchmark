from collections import Counter
import re

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "prd101-wd/sentiment_airline"


def word_count(text: str) -> int:
    return len(str(text).split())


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME)

    df = pd.DataFrame(dataset["train"])

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\n" + "=" * 80)
    print("FEEDBACK DISTRIBUTION")
    print("=" * 80)

    counts = Counter(df["feedback"])

    for label, count in sorted(counts.items()):
        percentage = count / len(df) * 100
        print(f"feedback={label}: {count} ({percentage:.2f}%)")

    # We interpret feedback=0 as negative/complaint candidates
    negative_df = df[df["feedback"] == 0].copy()

    negative_df["word_count"] = (
        negative_df["customer_review"]
        .astype(str)
        .apply(word_count)
    )

    negative_df["normalized_text"] = (
        negative_df["customer_review"]
        .astype(str)
        .apply(normalize_text)
    )

    print("\n" + "=" * 80)
    print("NEGATIVE / COMPLAINT CANDIDATES")
    print("=" * 80)
    print(f"Rows with feedback=0: {len(negative_df)}")

    print("\nWord length statistics:")
    print(negative_df["word_count"].describe())

    print("\nCounts above minimum word thresholds:")

    for threshold in [5, 10, 15, 20, 30, 40, 50]:
        count = (negative_df["word_count"] >= threshold).sum()
        print(f">= {threshold:2d} words: {count}")

    exact_duplicates = negative_df["customer_review"].duplicated().sum()
    normalized_duplicates = negative_df["normalized_text"].duplicated().sum()

    print("\n" + "=" * 80)
    print("DUPLICATES")
    print("=" * 80)
    print(f"Exact duplicates: {exact_duplicates}")
    print(f"Normalized duplicates: {normalized_duplicates}")

    print("\n" + "=" * 80)
    print("SAMPLE NEGATIVE EXAMPLES")
    print("=" * 80)

    sample = negative_df.sample(
        n=min(15, len(negative_df)),
        random_state=42,
    )

    for i, row in sample.iterrows():
        print(
            f"\nWords: {row['word_count']}\n"
            f"{row['customer_review']}"
        )


if __name__ == "__main__":
    main()