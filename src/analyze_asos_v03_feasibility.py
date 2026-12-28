import ast

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "UniqueData/asos-e-commerce-dataset"


def clean_value(value):
    if value is None:
        return ""

    value = str(value).strip()

    if value.lower() in {"", "none", "nan"}:
        return ""

    return value


def parse_description(value):
    """
    Extreu el contingut textual real del camp description d'ASOS.

    El camp acostuma a ser una llista de diccionaris:
    [
        {"Product Details": "..."},
        {"Brand": "..."},
        {"Size & Fit": "..."},
        ...
    ]
    """

    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        data = value
    else:
        try:
            data = ast.literal_eval(str(value))
        except (ValueError, SyntaxError):
            return clean_value(value)

    # Convertim un únic diccionari en una llista
    if isinstance(data, dict):
        data = [data]

    if not isinstance(data, list):
        return clean_value(value)

    parts = []

    # Seccions que volem conservar perquè contenen
    # informació real sobre el producte.
    allowed_sections = {
        "product details",
        "size & fit",
        "look after me",
        "about me",
    }

    for item in data:
        if not isinstance(item, dict):
            continue

        for key, val in item.items():
            key_normalized = str(key).strip().lower()

            if key_normalized not in allowed_sections:
                continue

            text = clean_value(val)

            if not text:
                continue

            # Eliminem Product Code incrustat
            if key_normalized == "product details":
                text = text.split("Product Code:")[0].strip()

            if text:
                parts.append(text)

    return " ".join(parts)


def word_count(text):
    return len(str(text).split())


def normalize_text(text):
    return " ".join(
        str(text).lower().split()
    )


def main():
    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)

    split_name = list(dataset.keys())[0]

    print(f"Using split: {split_name}")

    df = pd.DataFrame(dataset[split_name])

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)

    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    df["clean_text"] = df["description"].apply(
        parse_description
    )

    df = df[
        df["clean_text"].str.strip() != ""
    ].copy()

    df["word_count"] = df["clean_text"].apply(
        word_count
    )

    print(f"\nNon-empty parsed texts: {len(df)}")

    print("\n" + "=" * 80)
    print("LENGTH STATISTICS")
    print("=" * 80)

    print(df["word_count"].describe())

    print("\nCounts above thresholds:")

    for threshold in [
        50,
        60,
        70,
        80,
        90,
        100,
        110,
        120,
        130,
        140,
        150,
        160,
        170,
        180,
        200,
    ]:
        count = (
            df["word_count"] >= threshold
        ).sum()

        percentage = (
            count / len(df) * 100
        )

        print(
            f">= {threshold:3d} words: "
            f"{count:6d} ({percentage:.2f}%)"
        )

    print("\n" + "=" * 80)
    print("DUPLICATES")
    print("=" * 80)

    print(
        "Exact duplicates:",
        df["clean_text"].duplicated().sum(),
    )

    normalized = df["clean_text"].apply(
        normalize_text
    )

    print(
        "Normalized duplicates:",
        normalized.duplicated().sum(),
    )

    print("\n" + "=" * 80)
    print("CANDIDATE LENGTH RANGES")
    print("=" * 80)

    ranges = [
        (80, 120),
        (80, 140),
        (80, 150),
        (80, 160),
        (80, 180),
        (80, 200),
    ]

    for minimum, maximum in ranges:
        count = (
            (df["word_count"] >= minimum)
            & (df["word_count"] <= maximum)
        ).sum()

        print(
            f"{minimum:3d}-{maximum:3d}: "
            f"{count:6d}"
        )

    print("\n" + "=" * 80)
    print("RANDOM EXAMPLES >= 80 WORDS")
    print("=" * 80)

    candidates = df[
        df["word_count"] >= 80
    ]

    sample = candidates.sample(
        n=min(10, len(candidates)),
        random_state=42,
    )

    for _, row in sample.iterrows():
        print("\n" + "-" * 80)
        print(f"Words: {row['word_count']}")
        print(row["clean_text"][:1200])


if __name__ == "__main__":
    main()