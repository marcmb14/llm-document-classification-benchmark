from collections import Counter

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "joelniklaus/online_terms_of_service"

MIN_WORDS = 80
MAX_WORDS = 200


def word_count(text: str) -> int:
    if text is None:
        return 0

    return len(str(text).split())


def is_legally_relevant(row) -> bool:
    unfairness = str(row.get("unfairness_level", "")).strip()

    all_topics = row.get("all_topics")

    has_unfairness = (
        unfairness
        and unfairness.lower() != "untagged"
        and unfairness.lower() != "none"
        and unfairness.lower() != "nan"
    )

    has_topics = False

    if isinstance(all_topics, list):
        has_topics = len(all_topics) > 0
    elif all_topics is not None:
        value = str(all_topics).strip()
        has_topics = (
            value
            and value != "[]"
            and value.lower() != "none"
            and value.lower() != "nan"
        )

    return has_unfairness or has_topics


def build_fragments(company_df):
    """
    Agrupa frases consecutives d'una mateixa empresa.

    Es van concatenant frases fins arribar a MIN_WORDS.
    El fragment no pot superar MAX_WORDS.
    """

    company_df = company_df.sort_values("line_number")

    fragments = []

    current_sentences = []
    current_words = 0
    previous_line = None

    for _, row in company_df.iterrows():
        sentence = str(row["sentence"]).strip()
        line_number = row["line_number"]

        if not sentence:
            continue

        sentence_words = word_count(sentence)

        # Si hi ha un salt en les línies, tanquem el fragment actual
        if (
            previous_line is not None
            and line_number != previous_line + 1
        ):
            if MIN_WORDS <= current_words <= MAX_WORDS:
                fragments.append(
                    " ".join(current_sentences)
                )

            current_sentences = []
            current_words = 0

        # Si afegir la frase supera MAX_WORDS,
        # tanquem el fragment actual
        if current_words + sentence_words > MAX_WORDS:
            if current_words >= MIN_WORDS:
                fragments.append(
                    " ".join(current_sentences)
                )

            current_sentences = []
            current_words = 0

        current_sentences.append(sentence)
        current_words += sentence_words

        previous_line = line_number

    # Últim fragment
    if MIN_WORDS <= current_words <= MAX_WORDS:
        fragments.append(
            " ".join(current_sentences)
        )

    return fragments


def main():
    print(f"Loading dataset: {DATASET_NAME}")

    dataset = load_dataset(DATASET_NAME)

    df = pd.DataFrame(dataset["train"])

    print("\n" + "=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)

    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # Només anglès
    english = df[
        df["language"] == "en"
    ].copy()

    print(f"\nEnglish rows: {len(english)}")

    # Eliminem frases buides
    english = english[
        english["sentence"].notna()
    ].copy()

    english["sentence"] = (
        english["sentence"]
        .astype(str)
        .str.strip()
    )

    english = english[
        english["sentence"] != ""
    ].copy()

    print(
        f"Non-empty English rows: "
        f"{len(english)}"
    )

    print("\n" + "=" * 80)
    print("COMPANIES")
    print("=" * 80)

    print(
        f"Unique companies: "
        f"{english['company'].nunique()}"
    )

    company_counts = (
        english["company"]
        .value_counts()
    )

    print("\nSentences per company:")
    print(company_counts.describe())

    print("\nTop 10 companies:")
    print(company_counts.head(10))

    print("\n" + "=" * 80)
    print("LINE NUMBER ANALYSIS")
    print("=" * 80)

    print(
        f"Missing line_number: "
        f"{english['line_number'].isna().sum()}"
    )

    # Comprovació simple de duplicats de línia
    duplicated_lines = english.duplicated(
        subset=["company", "line_number"]
    ).sum()

    print(
        f"Duplicated company + line_number: "
        f"{duplicated_lines}"
    )

    print("\n" + "=" * 80)
    print("LEGAL RELEVANCE")
    print("=" * 80)

    legal_mask = english.apply(
        is_legally_relevant,
        axis=1,
    )

    legally_relevant = english[
        legal_mask
    ].copy()

    print(
        f"Legally relevant English rows: "
        f"{len(legally_relevant)}"
    )

    print("\n" + "=" * 80)
    print("FRAGMENT GENERATION")
    print("=" * 80)

    all_fragments = []

    fragments_per_company = Counter()

    for company, company_df in english.groupby(
        "company"
    ):
        fragments = build_fragments(company_df)

        fragments_per_company[company] = len(
            fragments
        )

        for fragment in fragments:
            all_fragments.append(
                {
                    "company": company,
                    "text": fragment,
                    "word_count": word_count(fragment),
                }
            )

    fragments_df = pd.DataFrame(
        all_fragments
    )

    print(
        f"Total fragments {MIN_WORDS}-{MAX_WORDS} words: "
        f"{len(fragments_df)}"
    )

    if fragments_df.empty:
        return

    print("\nFragment length statistics:")
    print(
        fragments_df[
            "word_count"
        ].describe()
    )

    print(
        f"\nCompanies producing fragments: "
        f"{fragments_df['company'].nunique()}"
    )

    print("\nFragments per company:")
    print(
        fragments_df["company"]
        .value_counts()
        .describe()
    )

    print("\nTop companies by fragments:")
    print(
        fragments_df["company"]
        .value_counts()
        .head(10)
    )

    print("\n" + "=" * 80)
    print("DUPLICATE ANALYSIS")
    print("=" * 80)

    print(
        "Exact duplicated fragments:",
        fragments_df["text"]
        .duplicated()
        .sum(),
    )

    print("\n" + "=" * 80)
    print("RANDOM FRAGMENT EXAMPLES")
    print("=" * 80)

    sample = fragments_df.sample(
        n=min(10, len(fragments_df)),
        random_state=42,
    )

    for _, row in sample.iterrows():
        print("\n" + "-" * 80)
        print(
            f"Company: {row['company']}"
        )
        print(
            f"Words: {row['word_count']}"
        )
        print(row["text"])


if __name__ == "__main__":
    main()