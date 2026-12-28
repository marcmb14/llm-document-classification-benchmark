import json
from collections import Counter

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "chenghao/tos_pp_dataset"
CONFIG_NAME = "privacy_glue__policy_detection"


def word_count(text: str) -> int:
    return len(str(text).split())


def main():
    print(f"Loading dataset: {DATASET_NAME}")
    print(f"Config: {CONFIG_NAME}")

    dataset = load_dataset(
        DATASET_NAME,
        CONFIG_NAME,
    )

    rows = []

    for raw_row in dataset["train"]:
        try:
            parsed = json.loads(raw_row["document"])
        except json.JSONDecodeError:
            continue

        document = parsed.get("document", {})
        classifications = parsed.get("classifications", [])

        text = document.get("text", "")
        title = document.get("title", "")

        labels = []

        for classification in classifications:
            labels.extend(
                classification.get("labels", [])
            )

        rows.append(
            {
                "title": title,
                "text": text,
                "labels": labels,
                "word_count": word_count(text),
            }
        )

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)

    print(f"Parsed rows: {len(rows)}")

    label_counter = Counter()

    for row in rows:
        for label in row["labels"]:
            label_counter[label] += 1

    print("\nLabel distribution:")

    for label, count in label_counter.most_common():
        print(f"{label}: {count}")

    policy_rows = [
        row
        for row in rows
        if "is_policy" in row["labels"]
    ]

    print("\n" + "=" * 80)
    print("IS_POLICY DOCUMENTS")
    print("=" * 80)

    print(f"is_policy rows: {len(policy_rows)}")

    if not policy_rows:
        return

    lengths = pd.Series(
        [row["word_count"] for row in policy_rows]
    )

    print("\nLength statistics:")
    print(lengths.describe())

    print("\nCounts above thresholds:")

    for threshold in [
        30,
        50,
        80,
        100,
        150,
        200,
        300,
    ]:
        count = (lengths >= threshold).sum()

        print(
            f">= {threshold:3d} words: "
            f"{count}"
        )

    texts = pd.Series(
        [row["text"] for row in policy_rows]
    )

    print("\nExact duplicated texts:")
    print(texts.duplicated().sum())

    print("\n" + "=" * 80)
    print("SAMPLE POLICY DOCUMENTS")
    print("=" * 80)

    sample_df = pd.DataFrame(policy_rows).sample(
        n=min(10, len(policy_rows)),
        random_state=42,
    )

    for _, row in sample_df.iterrows():
        print("\n" + "-" * 80)
        print(f"Title: {row['title']}")
        print(f"Words: {row['word_count']}")
        print(row["text"][:1000])


if __name__ == "__main__":
    main()