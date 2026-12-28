from datasets import load_dataset

from build_dataset_v03 import (
    clean_jacob_job,
    split_into_sentences,
    word_count,
)


DATASET_NAME = "jacob-hugging-face/job-descriptions"

BUCKETS = [
    (80, 119),
    (120, 159),
    (160, 200),
]

EXAMPLES_TO_SHOW = 10


def has_valid_fragment(text, minimum, maximum):
    sentences = split_into_sentences(text)

    lengths = [
        word_count(sentence)
        for sentence in sentences
    ]

    for start in range(len(sentences)):
        total = 0

        for end in range(start, len(sentences)):
            sentence_length = lengths[end]

            if total + sentence_length > maximum:
                break

            total += sentence_length

            if minimum <= total <= maximum:
                return True

    return False


def main():
    print(f"Loading {DATASET_NAME}")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
    )

    print("\n" + "=" * 80)
    print("GENERAL")
    print("=" * 80)

    print(f"Rows: {len(dataset)}")

    raw_lengths = []
    clean_lengths = []
    sentence_counts = []
    longest_sentence_lengths = []

    bucket_counts = {
        bucket: 0
        for bucket in BUCKETS
    }

    problematic = []

    for idx, row in enumerate(dataset):
        raw_text = row["job_description"]

        cleaned = clean_jacob_job(
            raw_text
        )

        raw_length = word_count(
            raw_text
        )

        clean_length = word_count(
            cleaned
        )

        sentences = split_into_sentences(
            cleaned
        )

        sentence_lengths = [
            word_count(sentence)
            for sentence in sentences
        ]

        raw_lengths.append(
            raw_length
        )

        clean_lengths.append(
            clean_length
        )

        sentence_counts.append(
            len(sentences)
        )

        longest_sentence_lengths.append(
            max(sentence_lengths)
            if sentence_lengths
            else 0
        )

        for bucket in BUCKETS:
            minimum, maximum = bucket

            if has_valid_fragment(
                cleaned,
                minimum,
                maximum,
            ):
                bucket_counts[
                    bucket
                ] += 1

        # Ens interessen especialment textos llargs
        # que NO permeten construir 80-119 paraules.
        if (
            clean_length >= 80
            and not has_valid_fragment(
                cleaned,
                80,
                119,
            )
        ):
            problematic.append(
                {
                    "idx": idx,
                    "raw": raw_text,
                    "clean": cleaned,
                    "clean_length": clean_length,
                    "sentence_lengths": (
                        sentence_lengths
                    ),
                }
            )

    print("\nWord length:")
    print(
        f"Raw mean: "
        f"{sum(raw_lengths) / len(raw_lengths):.2f}"
    )
    print(
        f"Clean mean: "
        f"{sum(clean_lengths) / len(clean_lengths):.2f}"
    )

    print("\nDocuments with at least N words:")

    for threshold in [
        80,
        120,
        160,
        200,
    ]:
        count = sum(
            length >= threshold
            for length in clean_lengths
        )

        print(
            f">= {threshold:3}: "
            f"{count}"
        )

    print("\nSentence segmentation:")

    print(
        "Mean sentences/document: "
        f"{sum(sentence_counts) / len(sentence_counts):.2f}"
    )

    print(
        "Documents detected as ONE sentence: "
        f"{sum(count == 1 for count in sentence_counts)}"
    )

    print(
        "Documents with longest sentence >119 words: "
        f"{sum(length > 119 for length in longest_sentence_lengths)}"
    )

    print(
        "Documents with longest sentence >200 words: "
        f"{sum(length > 200 for length in longest_sentence_lengths)}"
    )

    print("\n" + "=" * 80)
    print("VALID FRAGMENTS PER BUCKET")
    print("=" * 80)

    for (
        minimum,
        maximum,
    ), count in bucket_counts.items():

        print(
            f"{minimum}-{maximum}: "
            f"{count} documents"
        )

    print("\n" + "=" * 80)
    print(
        "EXAMPLES >=80 WORDS WITHOUT "
        "VALID 80-119 FRAGMENT"
    )
    print("=" * 80)

    for example in problematic[
        :EXAMPLES_TO_SHOW
    ]:
        print("\n" + "-" * 80)

        print(
            f"Index: "
            f"{example['idx']}"
        )

        print(
            f"Clean words: "
            f"{example['clean_length']}"
        )

        print(
            "Sentence lengths:"
        )

        print(
            example[
                "sentence_lengths"
            ]
        )

        print("\nRAW repr:")
        print(
            repr(
                str(example["raw"])[:1500]
            )
        )

        print("\nCLEAN TEXT:")
        print(
            example["clean"][:1500]
        )


if __name__ == "__main__":
    main()