import pandas as pd
from datasets import load_dataset


DATASET_NAME = "tasksource/esci"


def word_count(text: str) -> int:
    if text is None:
        return 0

    text = str(text).strip()

    if not text:
        return 0

    return len(text.split())


def build_product_text(row) -> str:
    parts = []

    title = row.get("product_title")
    description = row.get("product_description")
    bullets = row.get("product_bullet_point")

    if title and str(title).strip():
        parts.append(str(title).strip())

    if description and str(description).strip():
        parts.append(str(description).strip())

    if bullets and str(bullets).strip():
        parts.append(str(bullets).strip())

    return "\n".join(parts)


def main():
    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)

    df = pd.DataFrame(dataset["train"])

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)

    print(f"Rows: {len(df)}")
    print(f"Unique product IDs: {df['product_id'].nunique()}")

    print("\nProduct locale distribution:")
    print(df["product_locale"].value_counts())

    print("\n" + "=" * 80)
    print("DEDUPLICATING BY PRODUCT")
    print("=" * 80)

    # Per evitar que el mateix producte aparegui moltes vegades
    products = (
        df
        .drop_duplicates(subset=["product_id"])
        .copy()
    )

    print(f"Unique product rows: {len(products)}")

    # Ens quedem inicialment amb productes en anglès dels EUA
    products_us = products[
        products["product_locale"] == "us"
    ].copy()

    print(f"Unique US products: {len(products_us)}")

    products_us["clean_product_text"] = products_us.apply(
        build_product_text,
        axis=1,
    )

    products_us["word_count"] = (
        products_us["clean_product_text"]
        .apply(word_count)
    )

    print("\n" + "=" * 80)
    print("TEXT AVAILABILITY")
    print("=" * 80)

    print(
        "Products with description:",
        products_us["product_description"].notna().sum(),
    )

    print(
        "Products with bullet points:",
        products_us["product_bullet_point"].notna().sum(),
    )

    print(
        "Products with title:",
        products_us["product_title"].notna().sum(),
    )

    print("\n" + "=" * 80)
    print("LENGTH STATISTICS")
    print("=" * 80)

    print(products_us["word_count"].describe())

    print("\nCounts above thresholds:")

    for threshold in [
        20,
        30,
        50,
        80,
        100,
        150,
        200,
    ]:
        count = (
            products_us["word_count"]
            >= threshold
        ).sum()

        percentage = (
            count / len(products_us) * 100
        )

        print(
            f">= {threshold:3d} words: "
            f"{count:7d} ({percentage:.2f}%)"
        )

    print("\n" + "=" * 80)
    print("DUPLICATE TEXT ANALYSIS")
    print("=" * 80)

    exact_duplicates = (
        products_us["clean_product_text"]
        .duplicated()
        .sum()
    )

    print(
        f"Exact duplicated product texts: "
        f"{exact_duplicates}"
    )

    print("\n" + "=" * 80)
    print("RANDOM PRODUCT EXAMPLES")
    print("=" * 80)

    candidates = products_us[
        products_us["word_count"] >= 50
    ]

    sample = candidates.sample(
        n=min(10, len(candidates)),
        random_state=42,
    )

    for _, row in sample.iterrows():
        print("\n" + "-" * 80)
        print(f"Product ID: {row['product_id']}")
        print(f"Words: {row['word_count']}")
        print(row["clean_product_text"][:1500])


if __name__ == "__main__":
    main()