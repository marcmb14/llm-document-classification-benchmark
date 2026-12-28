import os
import random
import re

import pandas as pd
from datasets import load_dataset

from build_dataset_v03 import (
    clean_common_text,
    is_english_text,
    normalize_for_duplicate_check,
    word_count,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

OUTPUT_PATH = (
    "data/processed/"
    "yelp_v03_manual_annotation.csv"
)

SOURCE_DATASET = "Yelp/yelp_review_full"
SOURCE_SPLIT = "train"

# Yelp:
# 0 = 1 star
YELP_NEGATIVE_LABEL = 0

# Agafem marge perquè després de l'anotació
# necessitem 67 / 67 / 66 complaints reals.
CANDIDATES_PER_BUCKET = 120

LENGTH_BUCKETS = [
    (80, 119),
    (120, 159),
    (160, 200),
]


# =============================================================================
# REVIEW SEGMENTATION
# =============================================================================

def split_review_units(text):
    """
    Yelp conté errors, minúscules i estil informal.

    Per això no exigim una majúscula després
    del final d'una frase.
    """

    text = re.sub(
        r"\s+",
        " ",
        str(text),
    ).strip()

    if not text:
        return []

    units = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    return [
        unit.strip()
        for unit in units
        if unit.strip()
    ]


def extract_review_fragment(
    text,
    minimum,
    maximum,
    rng,
):
    """
    Extreu aleatòriament un fragment format
    per frases/unitats completes.
    """

    units = split_review_units(
        text
    )

    if not units:
        return None

    unit_lengths = [
        word_count(unit)
        for unit in units
    ]

    valid_fragments = []

    for start in range(
        len(units)
    ):
        current_units = []
        current_words = 0

        for end in range(
            start,
            len(units),
        ):
            unit = units[end]
            unit_words = (
                unit_lengths[end]
            )

            # Una sola unitat massa llarga
            # no és un fragment vàlid.
            if (
                not current_units
                and unit_words > maximum
            ):
                break

            if (
                current_words
                + unit_words
                > maximum
            ):
                break

            current_units.append(
                unit
            )

            current_words += (
                unit_words
            )

            if (
                minimum
                <= current_words
                <= maximum
            ):
                valid_fragments.append(
                    " ".join(
                        current_units
                    )
                )

    if not valid_fragments:
        return None

    return rng.choice(
        valid_fragments
    )


# =============================================================================
# BUILD ANNOTATION SAMPLE
# =============================================================================

def main():
    os.makedirs(
        "data/processed",
        exist_ok=True,
    )

    print(
        "=" * 80
    )
    print(
        "YELP V0.3 MANUAL COMPLAINT ANNOTATION"
    )
    print(
        "=" * 80
    )

    print(
        "\nLoading Yelp/yelp_review_full..."
    )

    dataset = load_dataset(
        SOURCE_DATASET,
        split=SOURCE_SPLIT,
    )

    print(
        f"Rows in train: "
        f"{len(dataset)}"
    )

    # -------------------------------------------------------------------------
    # Only 1-star reviews
    # -------------------------------------------------------------------------

    labels = dataset[
        "label"
    ]

    negative_indices = [
        idx
        for idx, label in enumerate(
            labels
        )
        if label == YELP_NEGATIVE_LABEL
    ]

    print(
        f"1-star reviews available: "
        f"{len(negative_indices)}"
    )

    # -------------------------------------------------------------------------
    # Selection
    # -------------------------------------------------------------------------

    selected_rows = []

    used_original_indices = set()
    used_normalized = set()

    for bucket_id, (
        minimum,
        maximum,
    ) in enumerate(
        LENGTH_BUCKETS
    ):

        rng = random.Random(
            RANDOM_STATE
            + 7000
            + bucket_id
        )

        indices = (
            negative_indices.copy()
        )

        rng.shuffle(
            indices
        )

        bucket_selected = 0

        print(
            "\nSelecting "
            f"{minimum}-{maximum} words..."
        )

        for idx in indices:

            if (
                idx
                in used_original_indices
            ):
                continue

            row = dataset[
                idx
            ]

            text = clean_common_text(
                row.get(
                    "text"
                )
            )

            if not text:
                continue

            if (
                word_count(text)
                < minimum
            ):
                continue

            fragment = (
                extract_review_fragment(
                    text=text,
                    minimum=minimum,
                    maximum=maximum,
                    rng=rng,
                )
            )

            if fragment is None:
                continue

            fragment_length = (
                word_count(
                    fragment
                )
            )

            if not (
                minimum
                <= fragment_length
                <= maximum
            ):
                continue

            # Comprovem la llengua sobre
            # el fragment que realment etiquetarem.
            if not is_english_text(
                fragment
            ):
                continue

            normalized = (
                normalize_for_duplicate_check(
                    fragment
                )
            )

            if (
                not normalized
                or normalized
                in used_normalized
            ):
                continue

            candidate_id = (
                f"yelp_"
                f"{minimum}_{maximum}_"
                f"{bucket_selected + 1:03d}"
            )

            selected_rows.append(
                {
                    "candidate_id": (
                        candidate_id
                    ),

                    "text": fragment,

                    "word_count": (
                        fragment_length
                    ),

                    "length_bucket": (
                        f"{minimum}-{maximum}"
                    ),

                    "source_dataset": (
                        SOURCE_DATASET
                    ),

                    "source_split": (
                        SOURCE_SPLIT
                    ),

                    "original_label": (
                        "1_star"
                    ),

                    "original_row_idx": (
                        idx
                    ),

                    # L'única columna que
                    # hauràs d'emplenar.
                    "manual_label": "",

                    # Opcional.
                    "manual_notes": "",
                }
            )

            used_original_indices.add(
                idx
            )

            used_normalized.add(
                normalized
            )

            bucket_selected += 1

            if (
                bucket_selected
                >= CANDIDATES_PER_BUCKET
            ):
                break

        print(
            f"Selected: "
            f"{bucket_selected}/"
            f"{CANDIDATES_PER_BUCKET}"
        )

        if (
            bucket_selected
            < CANDIDATES_PER_BUCKET
        ):
            raise RuntimeError(
                f"Not enough Yelp candidates "
                f"for bucket "
                f"{minimum}-{maximum}."
            )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    df = pd.DataFrame(
        selected_rows
    )

    print(
        "\nCandidate distribution:"
    )

    print(
        df[
            "length_bucket"
        ].value_counts()
    )

    print(
        f"\nTotal candidates: "
        f"{len(df)}"
    )

    print(
        f"\nExact duplicates: "
        f"{df['text'].duplicated().sum()}"
    )

    normalized = (
        df[
            "text"
        ]
        .apply(
            normalize_for_duplicate_check
        )
    )

    print(
        f"Normalized duplicates: "
        f"{normalized.duplicated().sum()}"
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )

    print(
        "\nSaved to:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "NEXT STEP: MANUAL ANNOTATION"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()