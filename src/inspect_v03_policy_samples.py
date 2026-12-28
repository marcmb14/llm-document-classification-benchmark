import pandas as pd


DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_news_job_policy_debug.csv"
)

RANDOM_STATE = 42
SAMPLES_PER_SOURCE = 5

POLICY_SOURCES = [
    "joelniklaus/online_terms_of_service",
    "chenghao/tos_pp_dataset",
]


def main():
    df = pd.read_csv(
        DATASET_PATH
    )

    df = df[
        df["label_text"]
        == "policy_or_terms"
    ]

    print("=" * 80)
    print("V0.3 POLICY / TERMS QUALITATIVE INSPECTION")
    print("=" * 80)

    for source in POLICY_SOURCES:

        source_df = df[
            df["source_dataset"]
            == source
        ]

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
                f"Length: "
                f"{row['text_length_words']} words"
            )

            print(
                f"Original: "
                f"{row['original_text_length_words']} words"
            )

            print(
                f"Bucket: "
                f"{row['length_bucket']}"
            )

            if pd.notna(
                row.get("source_group")
            ):
                print(
                    f"Source group: "
                    f"{row['source_group']}"
                )

            print("\nTEXT:\n")
            print(row["text"])


if __name__ == "__main__":
    main()