import pandas as pd


DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_news_debug.csv"
)

RANDOM_STATE = 42
SAMPLES_PER_SOURCE = 5


def main():
    df = pd.read_csv(DATASET_PATH)

    print("=" * 80)
    print("V0.3 NEWS QUALITATIVE INSPECTION")
    print("=" * 80)

    for source, source_df in df.groupby("source_dataset"):

        print("\n\n" + "=" * 80)
        print(f"SOURCE: {source}")
        print("=" * 80)

        sample = source_df.sample(
            n=SAMPLES_PER_SOURCE,
            random_state=RANDOM_STATE,
        )

        for _, row in sample.iterrows():

            print("\n" + "-" * 80)
            print(
                f"Length: {row['text_length_words']} words"
            )
            print(
                f"Original: "
                f"{row['original_text_length_words']} words"
            )
            print(
                f"Bucket: {row['length_bucket']}"
            )

            print("\nTEXT:\n")
            print(row["text"])


if __name__ == "__main__":
    main()