import pandas as pd
from datasets import load_dataset


DATASET_NAME = "Yelp/yelp_review_full"
RANDOM_STATE = 42
SAMPLE_SIZE = 100
MIN_WORDS = 50

OUTPUT_PATH = "data/processed/yelp_manual_validation_sample.csv"


def word_count(text: str) -> int:
    return len(str(text).split())


def main():
    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)
    df = pd.DataFrame(dataset["train"])

    # 1 estrella
    candidates = df[df["label"] == 0].copy()

    candidates["word_count"] = (
        candidates["text"]
        .astype(str)
        .apply(word_count)
    )

    candidates = candidates[
        candidates["word_count"] >= MIN_WORDS
    ].copy()

    sample = candidates.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )

    sample = sample[
        ["text", "word_count"]
    ].reset_index(drop=True)

    # Aquesta columna l'omplirem manualment
    sample["manual_label"] = ""

    sample.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nCandidate rows: {len(candidates)}")
    print(f"Sample size: {len(sample)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()