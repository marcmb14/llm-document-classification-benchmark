import hashlib
import os

import pandas as pd
from sklearn.model_selection import train_test_split


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3.csv"
)

SPLIT_DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_with_split.csv"
)

TRAIN_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_train.csv"
)

VALIDATION_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_validation.csv"
)

TEST_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_test.csv"
)

HASH_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_sha256.txt"
)


# =============================================================================
# HASH
# =============================================================================

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            sha256.update(
                block
            )

    return sha256.hexdigest()


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("FREEZING DATASET V0.3 + CREATING SPLITS")
    print("=" * 80)

    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        f"\nTotal documents: "
        f"{len(df)}"
    )

    split_parts = []

    # -------------------------------------------------------------------------
    # Split each source independently
    # -------------------------------------------------------------------------

    for source, source_df in df.groupby(
        "source_dataset",
        sort=True,
    ):

        if len(source_df) != 200:
            raise RuntimeError(
                f"{source}: expected 200 rows, "
                f"found {len(source_df)}."
            )

        # 140 train / 60 temporary
        train_df, temp_df = (
            train_test_split(
                source_df,
                train_size=140,
                test_size=60,
                random_state=RANDOM_STATE,
                shuffle=True,
            )
        )

        # 30 validation / 30 test
        validation_df, test_df = (
            train_test_split(
                temp_df,
                train_size=30,
                test_size=30,
                random_state=RANDOM_STATE,
                shuffle=True,
            )
        )

        train_df = train_df.copy()
        validation_df = (
            validation_df.copy()
        )
        test_df = test_df.copy()

        train_df["split"] = "train"

        validation_df[
            "split"
        ] = "validation"

        test_df["split"] = "test"

        split_parts.extend(
            [
                train_df,
                validation_df,
                test_df,
            ]
        )

    # -------------------------------------------------------------------------
    # Combine
    # -------------------------------------------------------------------------

    split_df = pd.concat(
        split_parts,
        ignore_index=True,
    )

    split_df = (
        split_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    print(
        "\nOverall split distribution:"
    )

    print(
        split_df[
            "split"
        ].value_counts()
    )

    print(
        "\nSplit x class:"
    )

    print(
        pd.crosstab(
            split_df["label_text"],
            split_df["split"],
        )
    )

    print(
        "\nSplit x source:"
    )

    print(
        pd.crosstab(
            split_df[
                "source_dataset"
            ],
            split_df["split"],
        )
    )

    expected_totals = {
        "train": 1400,
        "validation": 300,
        "test": 300,
    }

    for split, expected in (
        expected_totals.items()
    ):

        actual = (
            split_df[
                "split"
            ]
            .eq(split)
            .sum()
        )

        if actual != expected:
            raise RuntimeError(
                f"{split}: expected "
                f"{expected}, found {actual}."
            )

    for (
        source,
        source_df,
    ) in split_df.groupby(
        "source_dataset"
    ):

        counts = (
            source_df[
                "split"
            ]
            .value_counts()
        )

        expected = {
            "train": 140,
            "validation": 30,
            "test": 30,
        }

        for split, target in (
            expected.items()
        ):

            if (
                counts.get(
                    split,
                    0,
                )
                != target
            ):
                raise RuntimeError(
                    f"{source} / {split}: "
                    f"expected {target}."
                )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    os.makedirs(
        "data/processed",
        exist_ok=True,
    )

    split_df.to_csv(
        SPLIT_DATASET_PATH,
        index=False,
        encoding="utf-8",
    )

    split_df[
        split_df["split"]
        == "train"
    ].to_csv(
        TRAIN_PATH,
        index=False,
        encoding="utf-8",
    )

    split_df[
        split_df["split"]
        == "validation"
    ].to_csv(
        VALIDATION_PATH,
        index=False,
        encoding="utf-8",
    )

    split_df[
        split_df["split"]
        == "test"
    ].to_csv(
        TEST_PATH,
        index=False,
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Freeze original dataset hash
    # -------------------------------------------------------------------------

    dataset_hash = (
        calculate_sha256(
            DATASET_PATH
        )
    )

    with open(
        HASH_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            dataset_hash
            + "\n"
        )

    print(
        "\nSHA-256:"
    )

    print(
        dataset_hash
    )

    print(
        "\nDataset splits saved."
    )

    print(
        "\nV0.3 FROZEN SUCCESSFULLY."
    )


if __name__ == "__main__":
    main()