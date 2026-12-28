import json
import random
import re
from collections import defaultdict

import pandas as pd
from datasets import load_dataset

from build_dataset_v03 import (
    clean_common_text,
    normalize_for_duplicate_check,
    sample_source_by_length,
    word_count,
)


RANDOM_STATE = 42

LENGTH_BUCKETS = [
    (80, 119, 67),
    (120, 159, 67),
    (160, 200, 66),
]

MAX_PER_COMPANY = 15


# =============================================================================
# ONLINE TERMS OF SERVICE
# =============================================================================

def get_bucket(length):
    for minimum, maximum, _ in LENGTH_BUCKETS:
        if minimum <= length <= maximum:
            return f"{minimum}-{maximum}"

    return None


def intervals_overlap(
    start_a,
    end_a,
    start_b,
    end_b,
):
    return not (
        end_a < start_b
        or end_b < start_a
    )


def build_online_tos_candidates():
    print("\n" + "=" * 80)
    print("SOURCE A: joelniklaus/online_terms_of_service")
    print("=" * 80)

    dataset = load_dataset(
        "joelniklaus/online_terms_of_service",
        split="train",
    )

    # -------------------------------------------------------------------------
    # Agrupem frases angleses per empresa
    # -------------------------------------------------------------------------

    companies = defaultdict(list)

    for row in dataset:

        if row["language"] != "en":
            continue

        sentence = clean_common_text(
            row["sentence"]
        )

        if not sentence:
            continue

        companies[
            row["company"]
        ].append(
            (
                row["line_number"],
                sentence,
            )
        )

    print(
        f"\nCompanies: "
        f"{len(companies)}"
    )

    # -------------------------------------------------------------------------
    # Generem tots els fragments consecutius de frases completes
    # entre 80 i 200 paraules.
    # -------------------------------------------------------------------------

    candidates = []

    for company, items in companies.items():

        items = sorted(
            items,
            key=lambda item: item[0],
        )

        sentences = [
            sentence
            for _, sentence in items
        ]

        line_numbers = [
            line_number
            for line_number, _ in items
        ]

        lengths = [
            word_count(sentence)
            for sentence in sentences
        ]

        for start in range(
            len(sentences)
        ):

            parts = []
            total_words = 0

            for end in range(
                start,
                len(sentences),
            ):

                sentence_words = (
                    lengths[end]
                )

                # Si una sola frase supera 200 paraules,
                # no la dividim artificialment.
                if (
                    not parts
                    and sentence_words > 200
                ):
                    break

                if (
                    total_words
                    + sentence_words
                    > 200
                ):
                    break

                parts.append(
                    sentences[end]
                )

                total_words += (
                    sentence_words
                )

                if total_words >= 80:

                    bucket = get_bucket(
                        total_words
                    )

                    if bucket is None:
                        continue

                    candidates.append(
                        {
                            "company": company,
                            "start_index": start,
                            "end_index": end,
                            "start_line": (
                                line_numbers[start]
                            ),
                            "end_line": (
                                line_numbers[end]
                            ),
                            "text": " ".join(parts),
                            "word_count": total_words,
                            "bucket": bucket,
                        }
                    )

    candidates_df = pd.DataFrame(
        candidates
    )

    print(
        f"\nTotal candidate fragments: "
        f"{len(candidates_df)}"
    )

    print(
        "\nCandidate fragments per bucket:"
    )

    print(
        candidates_df[
            "bucket"
        ].value_counts()
    )

    print(
        "\nCompanies producing candidates:"
    )

    print(
        candidates_df[
            "company"
        ].nunique()
    )

    # -------------------------------------------------------------------------
    # Selecció final:
    #
    # - 67 / 67 / 66
    # - màxim 15 fragments per empresa
    # - sense intervals de frases solapats
    # - sense duplicats normalitzats
    #
    # Comencem pel bucket més llarg, que és el més restrictiu.
    # -------------------------------------------------------------------------

    rng = random.Random(
        RANDOM_STATE
    )

    targets = [
        ("160-200", 66),
        ("120-159", 67),
        ("80-119", 67),
    ]

    selected = []

    selected_intervals = defaultdict(
        list
    )

    company_counts = defaultdict(
        int
    )

    normalized_selected = set()

    for bucket, target_count in targets:

        bucket_candidates = (
            candidates_df[
                candidates_df["bucket"]
                == bucket
            ]
            .to_dict(
                orient="records"
            )
        )

        rng.shuffle(
            bucket_candidates
        )

        bucket_selected = 0

        for candidate in bucket_candidates:

            company = candidate[
                "company"
            ]

            if (
                company_counts[company]
                >= MAX_PER_COMPANY
            ):
                continue

            start = candidate[
                "start_index"
            ]

            end = candidate[
                "end_index"
            ]

            overlap = any(
                intervals_overlap(
                    start,
                    end,
                    selected_start,
                    selected_end,
                )
                for (
                    selected_start,
                    selected_end,
                ) in selected_intervals[
                    company
                ]
            )

            if overlap:
                continue

            normalized = (
                normalize_for_duplicate_check(
                    candidate["text"]
                )
            )

            if (
                not normalized
                or normalized
                in normalized_selected
            ):
                continue

            selected.append(
                candidate
            )

            selected_intervals[
                company
            ].append(
                (
                    start,
                    end,
                )
            )

            company_counts[
                company
            ] += 1

            normalized_selected.add(
                normalized
            )

            bucket_selected += 1

            if (
                bucket_selected
                >= target_count
            ):
                break

        print(
            f"\nSelected {bucket}: "
            f"{bucket_selected}/"
            f"{target_count}"
        )

    selected_df = pd.DataFrame(
        selected
    )

    print("\n" + "-" * 80)
    print("ONLINE TOS FINAL SELECTION")
    print("-" * 80)

    print(
        f"\nSelected rows: "
        f"{len(selected_df)}"
    )

    if not selected_df.empty:

        print(
            "\nBucket distribution:"
        )

        print(
            selected_df[
                "bucket"
            ].value_counts()
        )

        print(
            "\nCompanies represented:"
        )

        print(
            selected_df[
                "company"
            ].nunique()
        )

        print(
            "\nFragments per company:"
        )

        print(
            selected_df[
                "company"
            ]
            .value_counts()
        )

        print(
            "\nLength statistics:"
        )

        print(
            selected_df[
                "word_count"
            ].describe()
        )

        print(
            "\nExact duplicates:"
        )

        print(
            selected_df[
                "text"
            ]
            .duplicated()
            .sum()
        )

        normalized = (
            selected_df[
                "text"
            ]
            .apply(
                normalize_for_duplicate_check
            )
        )

        print(
            "\nNormalized duplicates:"
        )

        print(
            normalized
            .duplicated()
            .sum()
        )

    return selected_df


# =============================================================================
# PRIVACY GLUE
# =============================================================================

def clean_privacy_glue_document(raw_document):
    """
    Parseja el JSON del dataset i retorna únicament
    document.text quan l'etiqueta és is_policy.
    """

    if raw_document is None:
        return ""

    try:
        data = json.loads(
            raw_document
        )
    except (
        json.JSONDecodeError,
        TypeError,
    ):
        return ""

    classifications = data.get(
        "classifications",
        [],
    )

    labels = []

    for classification in classifications:
        labels.extend(
            classification.get(
                "labels",
                [],
            )
        )

    if "is_policy" not in labels:
        return ""

    document = data.get(
        "document",
        {},
    )

    text = document.get(
        "text",
        "",
    )

    if not text:
        return ""

    # -------------------------------------------------------------------------
    # Markdown: eliminem només marques de format,
    # no el contingut dels títols.
    # -------------------------------------------------------------------------

    # ### Privacy Policy -> Privacy Policy.
    text = re.sub(
        r"(?m)^\s*#{1,6}\s*(.*?)\s*$",
        r"\1.",
        text,
    )

    # Bullets Markdown
    text = re.sub(
        r"(?m)^\s*[*+-]\s+",
        "",
        text,
    )

    text = clean_common_text(
        text
    )

    return text


def build_privacy_glue_sample():
    print("\n" + "=" * 80)
    print("SOURCE B: chenghao/tos_pp_dataset")
    print("=" * 80)

    dataset = load_dataset(
        "chenghao/tos_pp_dataset",
        "privacy_glue__policy_detection",
        split="train",
    )

    rows = sample_source_by_length(
        dataset=dataset,
        text_column="document",
        source_dataset=(
            "chenghao/tos_pp_dataset"
        ),
        source_split="train",
        cleaner=(
            clean_privacy_glue_document
        ),
        label_text=(
            "policy_or_terms"
        ),
        seed=(
            RANDOM_STATE
            + 4000
        ),
    )

    df = pd.DataFrame(
        rows
    )

    print("\n" + "-" * 80)
    print("PRIVACY GLUE FINAL SELECTION")
    print("-" * 80)

    print(
        f"\nSelected rows: "
        f"{len(df)}"
    )

    print(
        "\nBucket distribution:"
    )

    print(
        df[
            "length_bucket"
        ].value_counts()
    )

    print(
        "\nLength statistics:"
    )

    print(
        df[
            "text_length_words"
        ].describe()
    )

    print(
        "\nExact duplicates:"
    )

    print(
        df[
            "text"
        ]
        .duplicated()
        .sum()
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
        "\nNormalized duplicates:"
    )

    print(
        normalized
        .duplicated()
        .sum()
    )

    return df


# =============================================================================
# MAIN
# =============================================================================

def main():

    online_tos = (
        build_online_tos_candidates()
    )

    privacy_glue = (
        build_privacy_glue_sample()
    )

    print("\n" + "=" * 80)
    print("FINAL POLICY FEASIBILITY")
    print("=" * 80)

    print(
        f"\nOnline ToS selected: "
        f"{len(online_tos)}"
    )

    print(
        f"Privacy Glue selected: "
        f"{len(privacy_glue)}"
    )

    if (
        len(online_tos) == 200
        and len(privacy_glue) == 200
    ):
        print(
            "\nPOLICY SOURCES FEASIBLE."
        )

    else:
        print(
            "\nPOLICY SOURCES NEED "
            "FURTHER ADJUSTMENT."
        )


if __name__ == "__main__":
    main()