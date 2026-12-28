from collections import Counter
import re
from statistics import mean, median

from datasets import load_dataset


DATASET_NAME = "jacob-hugging-face/job-descriptions"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def main() -> None:
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME)
    train = dataset["train"]

    print("\nBasic information:")
    print(f"Rows: {len(train)}")
    print(f"Columns: {train.column_names}")

    cleaned_rows = []

    for row in train:
        title = row["position_title"] or ""
        description = row["job_description"] or ""

        text = f"{title}. {description}".strip()
        normalized = normalize_text(text)
        wc = word_count(text)

        if wc >= 30:
            cleaned_rows.append({
                "company_name": row["company_name"],
                "position_title": title,
                "text": text,
                "normalized_text": normalized,
                "word_count": wc,
            })

    print("\nCleaned text analysis:")
    print(f"Rows with >= 30 words: {len(cleaned_rows)}")

    unique_texts = set(row["normalized_text"] for row in cleaned_rows)
    print(f"Unique cleaned texts: {len(unique_texts)}")

    duplicate_ratio = 1 - (len(unique_texts) / len(cleaned_rows)) if cleaned_rows else 0
    print(f"Approximate duplicate ratio: {duplicate_ratio:.2%}")

    lengths = [row["word_count"] for row in cleaned_rows]

    print("\nLength analysis:")
    print(f"Min words: {min(lengths)}")
    print(f"Max words: {max(lengths)}")
    print(f"Mean words: {mean(lengths):.2f}")
    print(f"Median words: {median(lengths):.2f}")

    print("\nMost common companies:")
    company_counts = Counter(row["company_name"] for row in cleaned_rows)
    for company, count in company_counts.most_common(15):
        print(f"- {company}: {count}")

    print("\nMost common position titles:")
    title_counts = Counter(row["position_title"] for row in cleaned_rows)
    for title, count in title_counts.most_common(15):
        print(f"- {title}: {count}")

    print("\nMost common duplicated texts:")
    text_counts = Counter(row["normalized_text"] for row in cleaned_rows)
    duplicated = [(text, count) for text, count in text_counts.most_common(5) if count > 1]

    if not duplicated:
        print("No duplicated cleaned texts found in top results.")
    else:
        for text, count in duplicated:
            print("\n" + "-" * 80)
            print(f"Repeated {count} times")
            print(text[:600])

    print("\nSample cleaned job postings:")
    seen = set()
    shown = 0

    for row in cleaned_rows:
        if row["normalized_text"] in seen:
            continue

        seen.add(row["normalized_text"])

        print("\n" + "=" * 80)
        print(f"Example {shown}")
        print(f"Company: {row['company_name']}")
        print(f"Position: {row['position_title']}")
        print(f"Words: {row['word_count']}")
        print(row["text"][:1500])

        shown += 1
        if shown >= 10:
            break


if __name__ == "__main__":
    main()