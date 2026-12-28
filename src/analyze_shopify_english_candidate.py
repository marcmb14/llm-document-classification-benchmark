import html
import re

from datasets import load_dataset
from langdetect import detect, DetectorFactory, LangDetectException


DATASET_NAME = "Shopify/product-catalogue"
SAMPLE_SIZE = 5000
RANDOM_STATE = 42

DetectorFactory.seed = RANDOM_STATE


def clean_text(text):
    if text is None:
        return ""

    text = html.unescape(str(text))

    # Eliminar blocs style/script si existeixen
    text = re.sub(
        r"<(style|script).*?>.*?</\1>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Eliminar etiquetes HTML
    text = re.sub(
        r"<[^>]+>",
        " ",
        text,
    )

    # Eliminar fragments típics de CSS
    text = re.sub(
        r"[.#]?[A-Za-z_-]+\s*\{[^{}]*\}",
        " ",
        text,
        flags=re.DOTALL,
    )

    # Normalitzar espais
    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def word_count(text):
    return len(text.split())


def is_english(text):
    if word_count(text) < 20:
        return False

    try:
        return detect(text[:2000]) == "en"
    except LangDetectException:
        return False


def main():
    print(
        f"Loading one dataset shard: "
        f"{DATASET_NAME}"
    )

    dataset = load_dataset(
        "parquet",
        data_files={
            "train": "hf://datasets/Shopify/product-catalogue/data/train-00000-of-00015.parquet"
        },
        split="train",
        streaming=True,
    )

    dataset = dataset.select_columns(
        [
            "product_title",
            "product_description",
            "ground_truth_category",
            "ground_truth_brand",
        ]
    )

    valid_rows = []
    language_counts = {}

    inspected = 0

    for row in dataset.take(SAMPLE_SIZE):
        inspected += 1

        raw_text = row["product_description"]

        cleaned = clean_text(raw_text)

        if not cleaned:
            continue

        try:
            language = detect(cleaned[:2000])
        except LangDetectException:
            language = "unknown"

        language_counts[language] = (
            language_counts.get(language, 0) + 1
        )

        if language != "en":
            continue

        valid_rows.append(
            {
                "title": row["product_title"],
                "text": cleaned,
                "word_count": word_count(cleaned),
                "category": row["ground_truth_category"],
                "brand": row["ground_truth_brand"],
            }
        )

    print("\n" + "=" * 80)
    print("LANGUAGE ANALYSIS")
    print("=" * 80)

    print(f"Rows inspected: {inspected}")

    print("\nTop detected languages:")

    for language, count in sorted(
        language_counts.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:15]:
        print(
            f"{language}: {count}"
        )

    print(
        f"\nEnglish descriptions: "
        f"{len(valid_rows)}"
    )

    if not valid_rows:
        return

    lengths = [
        row["word_count"]
        for row in valid_rows
    ]

    print("\n" + "=" * 80)
    print("ENGLISH LENGTH STATISTICS")
    print("=" * 80)

    print(
        f"Mean: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    sorted_lengths = sorted(lengths)

    print(
        f"Median: "
        f"{sorted_lengths[len(sorted_lengths) // 2]}"
    )

    print(f"Min: {min(lengths)}")
    print(f"Max: {max(lengths)}")

    print("\nCounts above thresholds:")

    for threshold in [
        50,
        80,
        100,
        120,
        150,
        180,
        200,
    ]:
        count = sum(
            length >= threshold
            for length in lengths
        )

        percentage = (
            count / len(lengths) * 100
        )

        print(
            f">= {threshold:3d}: "
            f"{count:5d} "
            f"({percentage:.2f}%)"
        )

    print("\n" + "=" * 80)
    print("RANDOM CLEAN ENGLISH EXAMPLES >= 80 WORDS")
    print("=" * 80)

    candidates = [
        row
        for row in valid_rows
        if row["word_count"] >= 80
    ]

    # Mostra reproduïble sense pandas
    import random

    rng = random.Random(RANDOM_STATE)

    sample = rng.sample(
        candidates,
        min(10, len(candidates)),
    )

    for row in sample:
        print("\n" + "-" * 80)
        print(f"Title: {row['title']}")
        print(f"Category: {row['category']}")
        print(f"Brand: {row['brand']}")
        print(f"Words: {row['word_count']}")
        print(row["text"][:1500])


if __name__ == "__main__":
    main()