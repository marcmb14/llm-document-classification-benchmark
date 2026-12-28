import ast
import re
from pathlib import Path
from typing import Callable

import pandas as pd
from datasets import load_dataset


RANDOM_STATE = 42
SAMPLES_PER_CLASS = 400
MAX_WORDS = 500

OUTPUT_DIR = Path("data/processed")
OUTPUT_DATASET = OUTPUT_DIR / "composite_business_docs_v0_1_1.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "composite_business_docs_v0_1_1_summary.csv"


LABELS = {
    "complaint": 0,
    "news": 1,
    "policy_or_terms": 2,
    "product_description": 3,
    "job_posting": 4,
}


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


def truncate_words(text: str, max_words: int = MAX_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def make_row(
    text: str,
    label_text: str,
    source_dataset: str,
    source_split: str,
    original_label: str | None,
) -> dict:
    text = clean_text(text)
    text = truncate_words(text)

    original_label_value = clean_text(original_label) if original_label is not None else "not_applicable"

    if not original_label_value:
        original_label_value = "not_applicable"

    return {
        "text": text,
        "label": LABELS[label_text],
        "label_text": label_text,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "original_label": original_label_value,
        "text_length_words": word_count(text),
    }


def collect_samples(
    dataset,
    processor: Callable[[dict], dict | None],
    label_text: str,
    target_samples: int = SAMPLES_PER_CLASS,
) -> list[dict]:
    rows = []
    seen_texts = set()

    shuffled_dataset = dataset.shuffle(seed=RANDOM_STATE)

    for raw_row in shuffled_dataset:
        processed = processor(raw_row)

        if processed is None:
            continue

        normalized = normalize_for_deduplication(processed["text"])

        if normalized in seen_texts:
            continue

        seen_texts.add(normalized)
        rows.append(processed)

        if len(rows) >= target_samples:
            break

    if len(rows) < target_samples:
        raise ValueError(
            f"Not enough samples for class '{label_text}'. "
            f"Needed {target_samples}, found {len(rows)}."
        )

    return rows


def build_complaint_samples() -> list[dict]:
    dataset_name = "WillisBack/dataset-financial-user-claim"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]
    label_feature = train.features["label"]

    def processor(row: dict) -> dict | None:
        text = clean_text(row["text"])

        if word_count(text) < 30:
            return None

        original_label = label_feature.int2str(row["label"])

        return make_row(
            text=text,
            label_text="complaint",
            source_dataset=dataset_name,
            source_split="train",
            original_label=original_label,
        )

    return collect_samples(train, processor, "complaint")


def build_news_samples() -> list[dict]:
    dataset_name = "KrossKinetic/SP500-Financial-News-Articles-Time-Series"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    def processor(row: dict) -> dict | None:
        title = clean_text(row["Title"])
        body = clean_text(row["Text"])
        text = clean_text(f"{title}. {body}")

        if word_count(text) < 30:
            return None

        return make_row(
            text=text,
            label_text="news",
            source_dataset=dataset_name,
            source_split="train",
            original_label="",
        )

    return collect_samples(train, processor, "news")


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


def build_policy_or_terms_samples() -> list[dict]:
    dataset_name = "joelniklaus/online_terms_of_service"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    def processor(row: dict) -> dict | None:
        if row["language"] != "en":
            return None

        text = clean_text(row["sentence"])

        if is_policy_noise(text):
            return None

        if not is_legally_relevant_policy(row):
            return None

        return make_row(
            text=text,
            label_text="policy_or_terms",
            source_dataset=dataset_name,
            source_split="train",
            original_label=row["unfairness_level"],
        )

    return collect_samples(train, processor, "policy_or_terms")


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


def build_product_description_samples() -> list[dict]:
    dataset_name = "UniqueData/asos-e-commerce-dataset"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    def processor(row: dict) -> dict | None:
        name = clean_text(row["name"])
        parsed_description = parse_product_description(row["description"])
        text = clean_text(f"{name}. {parsed_description}")

        if word_count(text) < 20:
            return None

        return make_row(
            text=text,
            label_text="product_description",
            source_dataset=dataset_name,
            source_split="train",
            original_label=clean_text(row["category"]),
        )

    return collect_samples(train, processor, "product_description")


def build_job_posting_samples() -> list[dict]:
    dataset_name = "jacob-hugging-face/job-descriptions"
    print(f"Loading {dataset_name}")

    dataset = load_dataset(dataset_name)
    train = dataset["train"]

    def processor(row: dict) -> dict | None:
        title = clean_text(row["position_title"])
        description = clean_text(row["job_description"])
        text = clean_text(f"{title}. {description}")

        if word_count(text) < 30:
            return None

        return make_row(
            text=text,
            label_text="job_posting",
            source_dataset=dataset_name,
            source_split="train",
            original_label=title,
        )

    return collect_samples(train, processor, "job_posting")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    builders = [
        build_complaint_samples,
        build_news_samples,
        build_policy_or_terms_samples,
        build_product_description_samples,
        build_job_posting_samples,
    ]

    for builder in builders:
        class_rows = builder()
        all_rows.extend(class_rows)
        print(f"Collected {len(class_rows)} samples.")

    df = pd.DataFrame(all_rows)

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    df.to_csv(OUTPUT_DATASET, index=False, encoding="utf-8")

    summary = (
        df.groupby("label_text")
        .agg(
            samples=("text", "count"),
            avg_words=("text_length_words", "mean"),
            median_words=("text_length_words", "median"),
            min_words=("text_length_words", "min"),
            max_words=("text_length_words", "max"),
        )
        .reset_index()
    )

    summary.to_csv(OUTPUT_SUMMARY, index=False, encoding="utf-8")

    print("\nDataset created successfully.")
    print(f"Dataset path: {OUTPUT_DATASET}")
    print(f"Summary path: {OUTPUT_SUMMARY}")

    print("\nClass distribution:")
    print(df["label_text"].value_counts().sort_index())

    print("\nLength summary:")
    print(summary)


if __name__ == "__main__":
    main()