from datasets import load_dataset


DATASET_NAME = "Shopify/product-catalogue"
SAMPLE_SIZE = 5000
RANDOM_STATE = 42


def word_count(text):
    if text is None:
        return 0

    text = str(text).strip()

    if not text:
        return 0

    return len(text.split())


def main():
    print(f"Loading dataset in streaming mode: {DATASET_NAME}")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True,
    )

    # Només ens interessen les columnes textuals.
    dataset = dataset.select_columns(
        [
            "product_title",
            "product_description",
            "ground_truth_category",
            "ground_truth_brand",
        ]
    )

    # Shuffle reproduïble sense carregar tot el dataset.
    dataset = dataset.shuffle(
        seed=RANDOM_STATE,
        buffer_size=10000,
    )

    lengths = []
    valid_examples = []

    for row in dataset.take(SAMPLE_SIZE):
        description = row["product_description"]

        if description is None:
            continue

        description = str(description).strip()

        if not description:
            continue

        wc = word_count(description)

        lengths.append(wc)

        if len(valid_examples) < 10 and wc >= 80:
            valid_examples.append(
                {
                    "title": row["product_title"],
                    "description": description,
                    "words": wc,
                    "category": row["ground_truth_category"],
                    "brand": row["ground_truth_brand"],
                }
            )

    print("\n" + "=" * 80)
    print("SAMPLE INFORMATION")
    print("=" * 80)

    print(f"Rows inspected: {SAMPLE_SIZE}")
    print(f"Non-empty descriptions: {len(lengths)}")

    if not lengths:
        return

    lengths_sorted = sorted(lengths)

    print(
        f"Mean length: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print(
        f"Median length: "
        f"{lengths_sorted[len(lengths_sorted) // 2]}"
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
            wc >= threshold
            for wc in lengths
        )

        percentage = (
            count / len(lengths) * 100
        )

        print(
            f">= {threshold:3d}: "
            f"{count:5d} ({percentage:.2f}%)"
        )

    print("\n" + "=" * 80)
    print("EXAMPLES >= 80 WORDS")
    print("=" * 80)

    for example in valid_examples:
        print("\n" + "-" * 80)
        print(f"Title: {example['title']}")
        print(f"Category: {example['category']}")
        print(f"Brand: {example['brand']}")
        print(f"Words: {example['words']}")
        print(example["description"][:1500])


if __name__ == "__main__":
    main()