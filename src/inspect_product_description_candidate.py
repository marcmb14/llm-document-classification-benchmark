from collections import Counter
import ast
import re

from datasets import load_dataset


DATASET_NAME = "UniqueData/asos-e-commerce-dataset"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_description(description: str) -> str:
    """
    Converts the raw ASOS description field into a cleaner text.
    The field usually looks like a Python-style list of dictionaries.
    """
    if description is None:
        return ""

    try:
        parsed = ast.literal_eval(description)
    except Exception:
        return re.sub(r"\s+", " ", description).strip()

    parts = []

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                for key, value in item.items():
                    if value:
                        parts.append(f"{key}: {value}")
            elif isinstance(item, str):
                parts.append(item)

    cleaned = " ".join(parts)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def main() -> None:
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME)
    train = dataset["train"]

    print("\nBasic information:")
    print(f"Rows: {len(train)}")
    print(f"Columns: {train.column_names}")

    sku_values = [row["sku"] for row in train if row["sku"] is not None]
    name_values = [row["name"] for row in train if row["name"]]
    raw_descriptions = [row["description"] for row in train if row["description"]]

    print("\nUniqueness analysis:")
    print(f"Unique SKUs: {len(set(sku_values))}")
    print(f"Unique names: {len(set(name_values))}")
    print(f"Unique raw descriptions: {len(set(raw_descriptions))}")

    cleaned_rows = []

    for row in train:
        cleaned_description = parse_description(row["description"])
        cleaned_text = f"{row['name']}. {cleaned_description}".strip()

        if len(cleaned_text.split()) >= 20:
            cleaned_rows.append({
                "name": row["name"],
                "sku": row["sku"],
                "category": row["category"],
                "cleaned_text": cleaned_text,
                "normalized_text": normalize_text(cleaned_text),
            })

    print("\nCleaned text analysis:")
    print(f"Rows with cleaned text >= 20 words: {len(cleaned_rows)}")

    unique_cleaned_texts = set(row["normalized_text"] for row in cleaned_rows)
    print(f"Unique cleaned texts: {len(unique_cleaned_texts)}")

    duplicate_ratio = 1 - (len(unique_cleaned_texts) / len(cleaned_rows)) if cleaned_rows else 0
    print(f"Approximate duplicate ratio: {duplicate_ratio:.2%}")

    print("\nMost common product names:")
    name_counts = Counter(row["name"] for row in cleaned_rows)
    for name, count in name_counts.most_common(10):
        print(f"- {name}: {count}")

    print("\nMost common cleaned descriptions:")
    text_counts = Counter(row["normalized_text"] for row in cleaned_rows)
    for text, count in text_counts.most_common(5):
        print("\n" + "-" * 80)
        print(f"Repeated {count} times")
        print(text[:500])

    print("\nSample cleaned product descriptions:")
    seen = set()
    shown = 0

    for row in cleaned_rows:
        if row["normalized_text"] in seen:
            continue

        seen.add(row["normalized_text"])

        print("\n" + "=" * 80)
        print(f"Example {shown}")
        print(f"Name: {row['name']}")
        print(f"SKU: {row['sku']}")
        print(f"Category: {row['category']}")
        print(row["cleaned_text"][:1500])

        shown += 1
        if shown >= 10:
            break


if __name__ == "__main__":
    main()