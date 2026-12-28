from pathlib import Path

import pandas as pd


DATASET_PATH = Path("data/processed/composite_business_docs_v0_2.csv")


def print_separator(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    df = pd.read_csv(DATASET_PATH)

    print_separator("BASIC INFORMATION")
    print(f"Dataset path: {DATASET_PATH}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print_separator("MISSING VALUES")
    print(df.isna().sum())

    print_separator("CLASS DISTRIBUTION")
    print(df["label_text"].value_counts().sort_index())

    print_separator("DUPLICATE ANALYSIS")
    duplicate_texts = df["text"].duplicated().sum()
    print(f"Exact duplicated texts: {duplicate_texts}")

    normalized_texts = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    normalized_duplicates = normalized_texts.duplicated().sum()
    print(f"Normalized duplicated texts: {normalized_duplicates}")

    print_separator("LENGTH QUANTILES BY CLASS")
    quantiles = (
        df.groupby("label_text")["text_length_words"]
        .quantile([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
        .unstack()
    )

    quantiles.columns = ["min", "q25", "median", "q75", "q90", "max"]
    print(quantiles)

    print_separator("SOURCE DATASETS")
    print(df.groupby(["label_text", "source_dataset"]).size())

    print_separator("SAMPLE EXAMPLES BY CLASS")

    for label_text in sorted(df["label_text"].unique()):
        print("\n" + "#" * 80)
        print(f"CLASS: {label_text}")
        print("#" * 80)

        samples = df[df["label_text"] == label_text].sample(
            n=3,
            random_state=42,
        )

        for i, (_, row) in enumerate(samples.iterrows()):
            print("\n" + "-" * 80)
            print(f"Example {i}")
            print(f"Label: {row['label_text']}")
            print(f"Original label: {row['original_label']}")
            print(f"Words: {row['text_length_words']}")
            print(row["text"][:1200])


if __name__ == "__main__":
    main()