import random
import re

from datasets import load_dataset
from langdetect import (
    detect,
    DetectorFactory,
    LangDetectException,
)

from build_dataset_v03 import (
    clean_common_text,
    normalize_for_duplicate_check,
    word_count,
)

from inspect_v03_product_feasibility import (
    SHOPIFY_DATA_FILE,
    SHOPIFY_MAX_ROWS,
    ESCI_MAX_UNIQUE_PRODUCTS,
    build_shopify_candidates,
    build_esci_candidates,
    select_200,
)


RANDOM_STATE = 42
DetectorFactory.seed = RANDOM_STATE

SAMPLES_PER_SOURCE = 5


def print_samples(
    source_name,
    selected,
):
    print("\n\n" + "=" * 80)
    print(f"SOURCE: {source_name}")
    print("=" * 80)

    rng = random.Random(
        RANDOM_STATE
    )

    sample = rng.sample(
        selected,
        SAMPLES_PER_SOURCE,
    )

    for row in sample:

        print("\n" + "-" * 80)

        print(
            f"Length: "
            f"{row['word_count']} words"
        )

        print(
            f"Original: "
            f"{row['original_word_count']} words"
        )

        print(
            f"Bucket: "
            f"{row['bucket']}"
        )

        print("\nTEXT:\n")

        print(
            row["text"]
        )


def main():

    print(
        "=" * 80
    )
    print(
        "V0.3 PRODUCT DESCRIPTION "
        "QUALITATIVE INSPECTION"
    )
    print(
        "=" * 80
    )

    shopify_candidates = (
        build_shopify_candidates()
    )

    shopify_selected = (
        select_200(
            candidates=(
                shopify_candidates
            ),
            source_name="Shopify",
            seed=(
                RANDOM_STATE
                + 5000
            ),
        )
    )

    print_samples(
        "Shopify/product-catalogue",
        shopify_selected,
    )

    esci_candidates = (
        build_esci_candidates()
    )

    esci_selected = (
        select_200(
            candidates=(
                esci_candidates
            ),
            source_name="ESCI",
            seed=(
                RANDOM_STATE
                + 6000
            ),
        )
    )

    print_samples(
        "tasksource/esci",
        esci_selected,
    )


if __name__ == "__main__":
    main()