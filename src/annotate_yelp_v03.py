import os

import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_PATH = (
    "data/processed/"
    "yelp_v03_manual_annotation.csv"
)

OUTPUT_PATH = (
    "data/processed/"
    "yelp_v03_manual_annotation_labeled.csv"
)

TARGETS = {
    "80-119": 67,
    "120-159": 67,
    "160-200": 66,
}

VALID_LABELS = {
    "c": "complaint",
    "n": "negative_review",
    "u": "unclear",
}


# =============================================================================
# HELPERS
# =============================================================================

def print_guidelines():
    print("=" * 80)
    print("YELP V0.3 MANUAL ANNOTATION")
    print("=" * 80)

    print(
        """
LABELS

[c] complaint
    Hi ha una queixa clara sobre un problema concret:
    mal servei, error, cobrament, producte defectuós,
    tracte inadequat, espera excessiva, incompliment,
    problema amb una reserva/comanda, etc.

[n] negative_review
    És una opinió negativa o valoració dolenta,
    però no presenta una queixa/problema prou clar.

[u] unclear
    El fragment no té prou context per decidir.

[q] quit
    Desa el progrés i surt.

IMPORTANT:
No etiquetis segons el fet que sigui una review d'1 estrella.
Decideix només a partir del text que veus.
"""
    )


def complaint_counts(df):
    labeled = df[
        df["manual_label"]
        == "complaint"
    ]

    return (
        labeled[
            "length_bucket"
        ]
        .value_counts()
        .to_dict()
    )


def targets_reached(df):
    counts = complaint_counts(
        df
    )

    for (
        bucket,
        target,
    ) in TARGETS.items():

        if (
            counts.get(
                bucket,
                0,
            )
            < target
        ):
            return False

    return True


def save(df):
    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    # -------------------------------------------------------------------------
    # Resume if previous progress exists
    # -------------------------------------------------------------------------

    if os.path.exists(
        OUTPUT_PATH
    ):
        print(
            f"Resuming from:\n"
            f"{OUTPUT_PATH}\n"
        )

        df = pd.read_csv(
            OUTPUT_PATH
        )

    else:
        df = pd.read_csv(
            INPUT_PATH
        )

    # NaN -> ""
    df["manual_label"] = (
        df[
            "manual_label"
        ]
        .fillna("")
        .astype(str)
    )

    df["manual_notes"] = (
        df[
            "manual_notes"
        ]
        .fillna("")
        .astype(str)
    )

    print_guidelines()

    # -------------------------------------------------------------------------
    # Process each bucket independently
    # -------------------------------------------------------------------------

    for (
        bucket,
        target,
    ) in TARGETS.items():

        while True:

            current_count = (
                (
                    (
                        df[
                            "length_bucket"
                        ]
                        == bucket
                    )
                    &
                    (
                        df[
                            "manual_label"
                        ]
                        == "complaint"
                    )
                )
                .sum()
            )

            if (
                current_count
                >= target
            ):
                print(
                    f"\nBucket {bucket}: "
                    f"target reached "
                    f"({current_count}/{target})"
                )

                break

            candidates = df[
                (
                    df[
                        "length_bucket"
                    ]
                    == bucket
                )
                &
                (
                    df[
                        "manual_label"
                    ]
                    == ""
                )
            ]

            if candidates.empty:
                raise RuntimeError(
                    f"No candidates left "
                    f"for bucket {bucket}. "
                    f"Only {current_count}/"
                    f"{target} complaints found."
                )

            idx = (
                candidates
                .index[0]
            )

            row = df.loc[
                idx
            ]

            print(
                "\n"
                + "=" * 80
            )

            print(
                f"BUCKET: "
                f"{bucket}"
            )

            print(
                f"COMPLAINTS: "
                f"{current_count}/"
                f"{target}"
            )

            print(
                f"CANDIDATE: "
                f"{row['candidate_id']}"
            )

            print(
                f"LENGTH: "
                f"{row['word_count']} words"
            )

            print(
                "-" * 80
            )

            print(
                "\n"
                + row["text"]
                + "\n"
            )

            print(
                "-" * 80
            )

            while True:

                answer = input(
                    "[c] complaint | "
                    "[n] negative review | "
                    "[u] unclear | "
                    "[q] quit: "
                )

                answer = (
                    answer
                    .strip()
                    .lower()
                )

                if answer == "q":
                    save(
                        df
                    )

                    print(
                        "\nProgress saved to:"
                    )

                    print(
                        OUTPUT_PATH
                    )

                    return

                if (
                    answer
                    in VALID_LABELS
                ):
                    break

                print(
                    "Invalid option."
                )

            df.at[
                idx,
                "manual_label"
            ] = VALID_LABELS[
                answer
            ]

            # Save after every annotation
            save(
                df
            )

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "ANNOTATION COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "\nComplaint distribution:"
    )

    print(
        df[
            df[
                "manual_label"
            ]
            == "complaint"
        ][
            "length_bucket"
        ]
        .value_counts()
    )

    print(
        "\nAll annotations:"
    )

    print(
        df[
            "manual_label"
        ]
        .value_counts()
    )

    save(
        df
    )

    print(
        "\nSaved to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()