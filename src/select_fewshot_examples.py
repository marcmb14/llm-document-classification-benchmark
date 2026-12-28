from pathlib import Path
import pandas as pd

RANDOM_STATE = 42

TRAIN_PATH = Path(
    "data/processed/composite_business_docs_v0_3_train.csv"
)

OUTPUT_PATH = Path(
    "data/processed/fewshot_examples_5shot_seed42.csv"
)

CLASSES = [
    "complaint",
    "job_posting",
    "news",
    "policy_or_terms",
    "product_description",
]


def main():
    df = pd.read_csv(TRAIN_PATH)

    required_columns = {"text", "label_text"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Falten columnes necessàries al train: {missing}"
        )

    selected = []

    for label in CLASSES:
        candidates = df[df["label_text"] == label]

        if candidates.empty:
            raise ValueError(
                f"No hi ha exemples de la classe '{label}'"
            )

        example = candidates.sample(
            n=1,
            random_state=RANDOM_STATE
        ).iloc[0].copy()

        selected.append(example)

    fewshot_df = pd.DataFrame(selected).reset_index(drop=True)

    # Informació útil per comprovar els exemples seleccionats
    fewshot_df["text_length_words"] = (
        fewshot_df["text"]
        .astype(str)
        .str.split()
        .str.len()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fewshot_df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== EXEMPLES 5-SHOT SELECCIONATS ===\n")

    for i, row in fewshot_df.iterrows():
        print(f"Example {i + 1}")
        print(f"Label: {row['label_text']}")

        if "source_dataset" in fewshot_df.columns:
            print(f"Source: {row['source_dataset']}")

        print(f"Words: {row['text_length_words']}")
        print("Text:")
        print(row["text"])
        print("\n" + "-" * 80 + "\n")

    print(
        "Total de paraules dels 5 exemples:",
        fewshot_df["text_length_words"].sum()
    )

    print(f"\nFitxer guardat a: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()