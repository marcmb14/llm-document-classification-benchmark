from collections import Counter
import re

from datasets import load_dataset


DATASET_NAME = "joelniklaus/online_terms_of_service"
MIN_WORDS = 8


def is_probably_noise(text: str) -> bool:
    if text is None:
        return True

    text = text.strip()

    if not text:
        return True

    if text.startswith("http://") or text.startswith("https://"):
        return True

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", text):
        return True

    if len(text.split()) < MIN_WORDS:
        return True

    return False


def is_legally_relevant(row: dict) -> bool:
    return (
        row["unfairness_level"] != "untagged"
        or len(row["all_topics"]) > 0
    )


def main() -> None:
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME)

    print("\nAvailable splits:")
    print(dataset)

    train = dataset["train"]

    english_rows = [row for row in train if row["language"] == "en"]

    clean_english_rows = [
        row for row in english_rows
        if not is_probably_noise(row["sentence"])
    ]

    legally_relevant_rows = [
        row for row in clean_english_rows
        if is_legally_relevant(row)
    ]

    print("\nFiltering summary:")
    print(f"Total train rows: {len(train)}")
    print(f"English rows: {len(english_rows)}")
    print(f"Clean English rows: {len(clean_english_rows)}")
    print(f"Legally relevant clean English rows: {len(legally_relevant_rows)}")

    print("\nUnfairness level distribution:")
    unfairness_counts = Counter(row["unfairness_level"] for row in legally_relevant_rows)
    for level, count in unfairness_counts.most_common():
        percentage = count / len(legally_relevant_rows) * 100
        print(f"- {level}: {count} ({percentage:.2f}%)")

    print("\nTopic distribution:")
    topic_counts = Counter()
    for row in legally_relevant_rows:
        for topic in row["all_topics"]:
            topic_counts[topic] += 1

    for topic, count in topic_counts.most_common():
        percentage = count / len(legally_relevant_rows) * 100
        print(f"- {topic}: {count} ({percentage:.2f}%)")

    print("\nCompanies in legally relevant rows:")
    company_counts = Counter(row["company"] for row in legally_relevant_rows)
    for company, count in company_counts.most_common(20):
        print(f"- {company}: {count}")

    print("\nSample legally relevant English sentences:")
    for i, row in enumerate(legally_relevant_rows[:20]):
        print("\n" + "-" * 80)
        print(f"Example {i}")
        print(f"Company: {row['company']}")
        print(f"Unfairness level: {row['unfairness_level']}")
        print(f"Topics: {row['all_topics']}")
        print(row["sentence"])


if __name__ == "__main__":
    main()