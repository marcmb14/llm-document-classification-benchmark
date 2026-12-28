import ast
import re
from collections import defaultdict
from statistics import mean, median

from datasets import load_dataset


RANDOM_STATE = 42

THRESHOLDS = [8, 20, 30, 40, 50, 60, 80, 100]


def clean_text(text: str) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_for_deduplication(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def add_unique_candidate(candidates: list[str], seen: set[str], text: str) -> None:
    text = clean_text(text)

    if not text:
        return

    normalized = normalize_for_deduplication(text)

    if normalized in seen:
        return

    seen.add(normalized)
    candidates.append(text)


def is_policy_noise(text: str) -> bool:
    text = clean_text(text)

    if not text:
        return True

    if text.startswith("http://") or text.startswith("https://"):
        return True

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", text):
        return True

    if word_count(text) < 8:
        return True

    return False


def is_legally_relevant_policy(row: dict) -> bool:
    return row["unfairness_level"] != "untagged" or len(row["all_topics"]) > 0


def parse_product_description(description: str) -> str:
    if description is None:
        return ""

    try:
        parsed = ast.literal_eval(description)
    except Exception:
        return clean_text(description)

    parts = []

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                for key, value in item.items():
                    value = clean_text(value)
                    if value:
                        parts.append(f"{key}: {value}")
            elif isinstance(item, str):
                item = clean_text(item)
                if item:
                    parts.append(item)

    return clean_text(" ".join(parts))


def collect_complaint_candidates() -> list[str]:
    dataset_name = "WillisBack/dataset-financial-user-claim"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    candidates = []
    seen = set()

    for row in train:
        text = clean_text(row["text"])
        add_unique_candidate(candidates, seen, text)

    return candidates


def collect_news_candidates() -> list[str]:
    dataset_name = "KrossKinetic/SP500-Financial-News-Articles-Time-Series"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    candidates = []
    seen = set()

    for row in train:
        title = clean_text(row["Title"])
        body = clean_text(row["Text"])
        text = clean_text(f"{title}. {body}")
        add_unique_candidate(candidates, seen, text)

    return candidates


def collect_policy_or_terms_candidates() -> list[str]:
    dataset_name = "joelniklaus/online_terms_of_service"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    candidates = []
    seen = set()

    for row in train:
        if row["language"] != "en":
            continue

        text = clean_text(row["sentence"])

        if is_policy_noise(text):
            continue

        if not is_legally_relevant_policy(row):
            continue

        add_unique_candidate(candidates, seen, text)

    return candidates


def collect_product_description_candidates() -> list[str]:
    dataset_name = "UniqueData/asos-e-commerce-dataset"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    candidates = []
    seen = set()

    for row in train:
        name = clean_text(row["name"])
        parsed_description = parse_product_description(row["description"])
        text = clean_text(f"{name}. {parsed_description}")

        add_unique_candidate(candidates, seen, text)

    return candidates


def collect_job_posting_candidates() -> list[str]:
    dataset_name = "jacob-hugging-face/job-descriptions"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    candidates = []
    seen = set()

    for row in train:
        title = clean_text(row["position_title"])
        description = clean_text(row["job_description"])
        text = clean_text(f"{title}. {description}")

        add_unique_candidate(candidates, seen, text)

    return candidates


def summarize_lengths(label_text: str, candidates: list[str]) -> None:
    lengths = [word_count(text) for text in candidates]

    print("\n" + "=" * 80)
    print(f"CLASS: {label_text}")
    print("=" * 80)

    print(f"Unique candidates: {len(candidates)}")

    if not lengths:
        print("No candidates found.")
        return

    print(f"Min words: {min(lengths)}")
    print(f"Max words: {max(lengths)}")
    print(f"Mean words: {mean(lengths):.2f}")
    print(f"Median words: {median(lengths):.2f}")

    print("\nAvailable candidates by minimum word threshold:")
    for threshold in THRESHOLDS:
        count = sum(length >= threshold for length in lengths)
        print(f"- >= {threshold:>3} words: {count}")


def main() -> None:
    collectors = {
        "complaint": collect_complaint_candidates,
        "news": collect_news_candidates,
        "policy_or_terms": collect_policy_or_terms_candidates,
        "product_description": collect_product_description_candidates,
        "job_posting": collect_job_posting_candidates,
    }

    all_counts = defaultdict(dict)

    for label_text, collector in collectors.items():
        candidates = collector()
        lengths = [word_count(text) for text in candidates]

        summarize_lengths(label_text, candidates)

        for threshold in THRESHOLDS:
            all_counts[label_text][threshold] = sum(length >= threshold for length in lengths)

    print("\n" + "=" * 80)
    print("GLOBAL FEASIBILITY TABLE")
    print("=" * 80)

    header = "class".ljust(22) + "".join([f">={t}".rjust(10) for t in THRESHOLDS])
    print(header)

    for label_text, threshold_counts in all_counts.items():
        row = label_text.ljust(22)
        for threshold in THRESHOLDS:
            row += str(threshold_counts[threshold]).rjust(10)
        print(row)


if __name__ == "__main__":
    main()