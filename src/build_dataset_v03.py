import html
import json
import os
import random
import re
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from langdetect import (
    detect,
    DetectorFactory,
    LangDetectException,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42
DetectorFactory.seed = RANDOM_STATE

OUTPUT_PATH = (
    "data/processed/composite_business_docs_v0_3.csv"
)

SUMMARY_PATH = (
    "data/processed/composite_business_docs_v0_3_summary.txt"
)

CLASS_TO_LABEL = {
    "complaint": 0,
    "job_posting": 1,
    "news": 2,
    "policy_or_terms": 3,
    "product_description": 4,
}

# Cada font aporta 200 documents.
# Distribució controlada de longitud.
LENGTH_BUCKETS = [
    (80, 119, 67),
    (120, 159, 67),
    (160, 200, 66),
]

MAX_ONLINE_TOS_PER_COMPANY = 15

SHOPIFY_DATA_FILE = (
    "hf://datasets/Shopify/product-catalogue/"
    "data/train-00000-of-00015.parquet"
)

SHOPIFY_MAX_ROWS = 5000
ESCI_MAX_UNIQUE_PRODUCTS = 5000

YELP_SELECTED_PATH = (
    "data/processed/yelp_v03_selected_200.csv"
)


# =============================================================================
# COMMON TEXT FUNCTIONS
# =============================================================================

def word_count(text):
    return len(str(text).split())


def normalize_for_duplicate_check(text):
    """
    Normalització utilitzada només per detectar duplicats.
    No modifica el text que rep el model.
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def clean_common_text(text):
    """
    Neteja comuna que conserva el contingut semàntic.
    """
    if text is None:
        return ""

    text = str(text)
    text = html.unescape(text)

    text = re.sub(
        r"<(style|script).*?>.*?</\1>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"www\.\S+", " ", text, flags=re.IGNORECASE)

    replacements = {
        "â€™": "'",
        "â€˜": "'",
        "â€œ": '"',
        "â€": '"',
        "â€“": "-",
        "â€”": "-",
        "\xa0": " ",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"\s+", " ", text).strip()

    if text.lower() in {"", "none", "nan"}:
        return ""

    return text


# =============================================================================
# GENERAL SENTENCE SEGMENTATION
# =============================================================================

def split_into_sentences(text):
    """
    Separació simple de frases per textos normals.

    S'exigeix que després del final de frase hi hagi una majúscula o número
    per reduir errors amb abreviatures, especialment en articles de notícies.
    """
    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+(?=["\']?[A-Z0-9])',
        text,
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def extract_random_fragment(text, minimum, maximum, rng):
    """
    Extreu un fragment format per frases completes.
    """
    sentences = split_into_sentences(text)

    if not sentences:
        return None

    sentence_lengths = [word_count(sentence) for sentence in sentences]
    valid_fragments = []

    for start in range(len(sentences)):
        current_sentences = []
        current_words = 0

        for end in range(start, len(sentences)):
            sentence = sentences[end]
            sentence_words = sentence_lengths[end]

            if not current_sentences and sentence_words > maximum:
                break

            if current_words + sentence_words > maximum:
                break

            current_sentences.append(sentence)
            current_words += sentence_words

            if minimum <= current_words <= maximum:
                valid_fragments.append(" ".join(current_sentences))

    if not valid_fragments:
        return None

    return rng.choice(valid_fragments)


# =============================================================================
# JOB-POSTING SEGMENTATION
# =============================================================================

def split_job_into_units(text):
    """
    Segmentació específica per ofertes de feina.

    Alguns datasets de job postings estan normalitzats pràcticament
    completament en minúscules, per tant no podem exigir una majúscula
    després del punt.
    """
    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        return []

    units = re.split(r"(?<=[.!?])\s+", text)

    return [unit.strip() for unit in units if unit.strip()]


def extract_random_job_fragment(text, minimum, maximum, rng):
    """
    Extreu un fragment de job posting utilitzant unitats estructurals.
    """
    units = split_job_into_units(text)

    if not units:
        return None

    unit_lengths = [word_count(unit) for unit in units]
    valid_fragments = []

    for start in range(len(units)):
        current_units = []
        current_words = 0

        for end in range(start, len(units)):
            unit = units[end]
            unit_words = unit_lengths[end]

            if not current_units and unit_words > maximum:
                break

            if current_words + unit_words > maximum:
                break

            current_units.append(unit)
            current_words += unit_words

            if minimum <= current_words <= maximum:
                valid_fragments.append(" ".join(current_units))

    if not valid_fragments:
        return None

    return rng.choice(valid_fragments)


# =============================================================================
# NEWS-SPECIFIC CLEANING
# =============================================================================

def normalize_financial_tickers(text):
    """
    Elimina formats de ticker especialment característics de fonts financeres.
    """
    text = re.sub(
        r"\(\s*[A-Z0-9]{1,10}\.[A-Z]{1,4}\s*\)",
        " ",
        text,
    )

    text = re.sub(
        r"(?<!\w)\.[A-Z]{2,6}\b",
        " ",
        text,
    )

    text = re.sub(
        r"\b\d{4,6}\.[A-Z]{1,4}\b",
        " ",
        text,
    )

    return re.sub(r"\s+", " ", text).strip()


def clean_sp500_news(text):
    text = clean_common_text(text)
    text = normalize_financial_tickers(text)

    text = re.sub(
        r"\bCNBC(?: Pro)?(?:'s)?\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", text).strip()


def clean_reuters_news(text):
    text = clean_common_text(text)
    text = normalize_financial_tickers(text)

    text = re.sub(
        r"\(\s*Reporting by .*?\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\(\s*Additional reporting by .*?\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\(\s*Editing by .*?\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", text).strip()


# =============================================================================
# JOB-POSTING-SPECIFIC CLEANING
# =============================================================================

def is_english_text(text):
    """
    Comprovació complementària de llengua.
    """
    if word_count(text) < 30:
        return False

    try:
        return detect(text[:2000]) == "en"
    except LangDetectException:
        return False


def normalize_job_structure(text):
    """
    Normalitza salts de línia, bullets i marques de format de job postings.
    """
    if text is None:
        return ""

    text = str(text)

    text = (
        text
        .replace("\u200b", " ")
        .replace("\u200c", " ")
        .replace("\u200d", " ")
        .replace("\ufeff", " ")
    )

    text = text.replace("**", "")
    text = text.replace("__", "")

    text = re.sub(
        r"<br\s*/?>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"</(?:p|div|li|ul|ol|h[1-6])>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"[•●▪◦■►➢]+", "\n", text)
    text = re.sub(r"(?m)^\s*[-–—]\s+", "\n", text)

    units = [
        unit.strip()
        for unit in re.split(r"[\r\n]+", text)
        if unit.strip()
    ]

    normalized_units = []

    for unit in units:
        unit = re.sub(r"[;:]+$", ".", unit)

        if re.search(r'[.!?]["\']?$', unit):
            normalized_units.append(unit)
        else:
            normalized_units.append(unit + ".")

    return " ".join(normalized_units)


def clean_jacob_job(text):
    text = normalize_job_structure(text)
    return clean_common_text(text)


def clean_lang_uk_job(text):
    text = normalize_job_structure(text)
    text = clean_common_text(text)

    if not text:
        return ""

    if not is_english_text(text):
        return ""

    return text


# =============================================================================
# POLICY-SPECIFIC CLEANING
# =============================================================================

def clean_privacy_glue_document(raw_document):
    """
    Parseja el JSON de privacy_glue__policy_detection i retorna només
    document.text quan el document està etiquetat com is_policy.
    """
    if raw_document is None:
        return ""

    if isinstance(raw_document, dict):
        data = raw_document
    else:
        try:
            data = json.loads(raw_document)
        except (json.JSONDecodeError, TypeError):
            return ""

    classifications = data.get("classifications", [])
    labels = []

    for classification in classifications:
        labels.extend(classification.get("labels", []))

    if "is_policy" not in labels:
        return ""

    document = data.get("document", {})
    text = document.get("text", "")

    if not text:
        return ""

    # Markdown headings: mantenim el contingut però eliminem la marca.
    text = re.sub(
        r"(?m)^\s*#{1,6}\s*(.*?)\s*$",
        r"\1.",
        text,
    )

    # Bullets Markdown: eliminem només el marcador.
    text = re.sub(
        r"(?m)^\s*[*+-]\s+",
        "",
        text,
    )

    return clean_common_text(text)


def get_length_bucket(length):
    for minimum, maximum, _ in LENGTH_BUCKETS:
        if minimum <= length <= maximum:
            return f"{minimum}-{maximum}"
    return None


def intervals_overlap(start_a, end_a, start_b, end_b):
    return not (
        end_a < start_b
        or end_b < start_a
    )



# =============================================================================
# COMPLAINT-SPECIFIC CLEANING / SEGMENTATION
# =============================================================================

def clean_financial_complaint(text):
    """
    Neteja conservadora dels consumer complaints de CFPB.

    El dataset conté marques d'anonimització com XXXX i XX/XX/XXXX.
    Les eliminem perquè són artefactes específics de la font i no
    contingut semàntic útil per identificar una queixa.
    """
    text = clean_common_text(text)

    if not text:
        return ""

    # Dates/identificadors completament anonimitzats.
    text = re.sub(
        r"\bX{2,}(?:[/.\-]X{2,}){1,2}\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Altres tokens anonimitzats.
    text = re.sub(
        r"\bX{2,}\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Conservem l'import però eliminem claus pròpies del preprocessament.
    text = re.sub(
        r"\{\s*(\$?\s*[\d,.]+)\s*\}",
        r"\1",
        text,
    )

    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def split_complaint_units(text):
    """
    Segmentació tolerant per complaints i reviews informals.
    No exigeix majúscula després del punt.
    """
    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        return []

    units = re.split(r"(?<=[.!?])\s+", text)
    return [unit.strip() for unit in units if unit.strip()]


def extract_random_complaint_fragment(text, minimum, maximum, rng):
    units = split_complaint_units(text)

    if not units:
        return None

    unit_lengths = [word_count(unit) for unit in units]
    valid_fragments = []

    for start in range(len(units)):
        current_units = []
        current_words = 0

        for end in range(start, len(units)):
            unit = units[end]
            unit_words = unit_lengths[end]

            if not current_units and unit_words > maximum:
                break

            if current_words + unit_words > maximum:
                break

            current_units.append(unit)
            current_words += unit_words

            if minimum <= current_words <= maximum:
                valid_fragments.append(" ".join(current_units))

    if not valid_fragments:
        return None

    return rng.choice(valid_fragments)

# =============================================================================
# GENERIC SOURCE SAMPLING
# =============================================================================

def sample_source_by_length(
    dataset,
    text_column,
    source_dataset,
    source_split,
    cleaner,
    label_text,
    seed,
    fragment_extractor=extract_random_fragment,
    original_label="not_applicable",
):
    """
    Selecciona exactament les quantitats definides a LENGTH_BUCKETS.
    Cada document original només pot aparèixer una vegada.
    """
    selected_rows = []
    used_indices = set()
    used_normalized_fragments = set()

    for bucket_id, (minimum, maximum, target_count) in enumerate(LENGTH_BUCKETS):
        print(
            f"\nSelecting {source_dataset}"
            f" | {minimum}-{maximum} words"
            f" | target={target_count}"
        )

        bucket_rng = random.Random(seed + bucket_id)
        indices = list(range(len(dataset)))
        bucket_rng.shuffle(indices)
        bucket_selected = 0

        for idx in indices:
            if idx in used_indices:
                continue

            row = dataset[idx]
            raw_text = row.get(text_column)
            cleaned_text = cleaner(raw_text)

            if not cleaned_text:
                continue

            original_length = word_count(cleaned_text)

            if original_length < minimum:
                continue

            fragment = fragment_extractor(
                cleaned_text,
                minimum,
                maximum,
                bucket_rng,
            )

            if fragment is None:
                continue

            fragment_length = word_count(fragment)

            if not (minimum <= fragment_length <= maximum):
                continue

            normalized = normalize_for_duplicate_check(fragment)

            if (
                not normalized
                or normalized in used_normalized_fragments
            ):
                continue

            selected_rows.append(
                {
                    "text": fragment,
                    "label": CLASS_TO_LABEL[label_text],
                    "label_text": label_text,
                    "source_dataset": source_dataset,
                    "source_split": source_split,
                    "source_group": None,
                    "original_label": original_label,
                    "text_length_words": fragment_length,
                    "original_text_length_words": original_length,
                    "length_bucket": f"{minimum}-{maximum}",
                }
            )

            used_indices.add(idx)
            used_normalized_fragments.add(normalized)
            bucket_selected += 1

            if bucket_selected >= target_count:
                break

        print(f"Selected: {bucket_selected}/{target_count}")

        if bucket_selected < target_count:
            raise RuntimeError(
                f"Not enough samples for {source_dataset} "
                f"in bucket {minimum}-{maximum}. "
                f"Found {bucket_selected}, needed {target_count}."
            )

    return selected_rows


# =============================================================================
# NEWS CLASS
# =============================================================================

def build_news_class():
    print("\n" + "=" * 80)
    print("BUILDING CLASS: news")
    print("=" * 80)

    print(
        "\nLoading "
        "KrossKinetic/SP500-Financial-News-Articles-Time-Series"
    )

    sp500_dataset = load_dataset(
        "KrossKinetic/SP500-Financial-News-Articles-Time-Series"
    )
    sp500_split = "train"

    sp500_rows = sample_source_by_length(
        dataset=sp500_dataset[sp500_split],
        text_column="Text",
        source_dataset=(
            "KrossKinetic/SP500-Financial-News-Articles-Time-Series"
        ),
        source_split=sp500_split,
        cleaner=clean_sp500_news,
        label_text="news",
        seed=RANDOM_STATE,
    )

    print("\nLoading danidanou/Reuters_Financial_News")

    reuters_dataset = load_dataset(
        "danidanou/Reuters_Financial_News"
    )
    reuters_split = "train"

    reuters_rows = sample_source_by_length(
        dataset=reuters_dataset[reuters_split],
        text_column="Article",
        source_dataset="danidanou/Reuters_Financial_News",
        source_split=reuters_split,
        cleaner=clean_reuters_news,
        label_text="news",
        seed=RANDOM_STATE + 1000,
    )

    return sp500_rows + reuters_rows


# =============================================================================
# JOB POSTING CLASS
# =============================================================================

def build_job_posting_class():
    print("\n" + "=" * 80)
    print("BUILDING CLASS: job_posting")
    print("=" * 80)

    print("\nLoading jacob-hugging-face/job-descriptions")

    jacob_dataset = load_dataset(
        "jacob-hugging-face/job-descriptions"
    )
    jacob_split = "train"

    jacob_rows = sample_source_by_length(
        dataset=jacob_dataset[jacob_split],
        text_column="job_description",
        source_dataset="jacob-hugging-face/job-descriptions",
        source_split=jacob_split,
        cleaner=clean_jacob_job,
        label_text="job_posting",
        seed=RANDOM_STATE + 2000,
        fragment_extractor=extract_random_job_fragment,
    )

    print(
        "\nLoading "
        "lang-uk/recruitment-dataset-job-descriptions-english"
    )

    lang_uk_dataset = load_dataset(
        "lang-uk/recruitment-dataset-job-descriptions-english"
    )
    lang_uk_split = "train"

    lang_uk_rows = sample_source_by_length(
        dataset=lang_uk_dataset[lang_uk_split],
        text_column="Long Description",
        source_dataset=(
            "lang-uk/recruitment-dataset-job-descriptions-english"
        ),
        source_split=lang_uk_split,
        cleaner=clean_lang_uk_job,
        label_text="job_posting",
        seed=RANDOM_STATE + 3000,
        fragment_extractor=extract_random_job_fragment,
    )

    return jacob_rows + lang_uk_rows



# =============================================================================
# PRODUCT-DESCRIPTION-SPECIFIC CLEANING / SEGMENTATION
# =============================================================================

def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, list):
        value = " ".join(
            str(item)
            for item in value
            if item is not None
        )

    text = str(value).strip()

    if text.lower() in {"", "none", "nan"}:
        return ""

    return text


def remove_residual_css(text):
    """
    Elimina blocs CSS que alguns listings porten com a text cru.
    """
    previous = None

    while previous != text:
        previous = text
        text = re.sub(
            r"(?:\.[A-Za-z_-][\w-]*|#[A-Za-z_-][\w-]*|"
            r"table|tr|td|th|iframe|object|embed)"
            r"[^{}]{0,250}\{[^{}]*\}",
            " ",
            text,
            flags=re.IGNORECASE,
        )

    return text


def truncate_strong_commerce_boilerplate(text):
    """
    Talla seccions clarament alienes a la descripció del producte:
    política de devolució/enviament, termes o blocs explícits de keywords.
    """
    markers = [
        r"\bReturns?, Refunds?(?:,| and) Replacements\b",
        r"\bReturn Policy\b",
        r"\bRefund Policy\b",
        r"\bShipping Policy\b",
        r"\bDelivery Policy\b",
        r"\bTerms and Conditions\b",
        r"\bKeywords?\s*[:-]",
    ]

    cut_positions = []

    for marker in markers:
        match = re.search(
            marker,
            text,
            flags=re.IGNORECASE,
        )

        if match:
            cut_positions.append(match.start())

    if cut_positions:
        text = text[:min(cut_positions)]

    return text.strip()


def has_residual_source_artifact(text):
    lowered = text.lower()

    css_markers = [
        "border-collapse",
        "padding-bottom",
        "font-size:",
        "position: absolute",
        "overflow: hidden",
        ".embed-container",
        ".iframe-container",
    ]

    if any(marker in lowered for marker in css_markers):
        return True

    metadata_markers = [
        "mongo_id",
        "graingersku",
        "zoro_no",
        "gpsr safety attestation",
        "supplier declared",
        "product site launch date",
    ]

    metadata_hits = sum(
        marker in lowered
        for marker in metadata_markers
    )

    return metadata_hits >= 2


def normalize_product_structure(text):
    """
    Conserva estructura útil dels listings abans de la neteja comuna.
    """
    if text is None:
        return ""

    text = str(text)

    text = (
        text
        .replace("\u200b", " ")
        .replace("\u200c", " ")
        .replace("\u200d", " ")
        .replace("\ufeff", " ")
    )

    text = remove_residual_css(text)

    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"</(?:p|div|li|ul|ol|h[1-6])>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"[•●▪◦■►➢]+", "\n", text)
    text = re.sub(r"(?m)^\s*[*+-]\s+", "\n", text)
    text = text.replace("**", "").replace("__", "")

    units = [
        unit.strip()
        for unit in re.split(r"[\r\n]+", text)
        if unit.strip()
    ]

    normalized_units = []

    for unit in units:
        unit = re.sub(r"[;:]+$", ".", unit)

        if re.search(r'[.!?]["\']?$', unit):
            normalized_units.append(unit)
        else:
            normalized_units.append(unit + ".")

    text = clean_common_text(" ".join(normalized_units))
    text = truncate_strong_commerce_boilerplate(text)

    return re.sub(r"\s+", " ", text).strip()


def split_product_units(text):
    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        return []

    return [
        unit.strip()
        for unit in re.split(r"(?<=[.!?])\s+", text)
        if unit.strip()
    ]


def extract_product_fragment(text, minimum, maximum, rng):
    units = split_product_units(text)

    if not units:
        return None

    unit_lengths = [word_count(unit) for unit in units]
    valid_fragments = []

    for start in range(len(units)):
        current_units = []
        current_words = 0

        for end in range(start, len(units)):
            unit = units[end]
            unit_words = unit_lengths[end]

            if not current_units and unit_words > maximum:
                break

            if current_words + unit_words > maximum:
                break

            current_units.append(unit)
            current_words += unit_words

            if minimum <= current_words <= maximum:
                valid_fragments.append(" ".join(current_units))

    if not valid_fragments:
        return None

    return rng.choice(valid_fragments)


def select_product_200(candidates, source_name, source_split, seed):
    selected = []
    used_ids = set()
    used_normalized = set()

    for bucket_id, (minimum, maximum, target_count) in enumerate(LENGTH_BUCKETS):
        rng = random.Random(seed + bucket_id)
        indices = list(range(len(candidates)))
        rng.shuffle(indices)

        bucket_selected = 0

        for idx in indices:
            candidate = candidates[idx]
            unique_id = candidate["unique_id"]

            if unique_id in used_ids:
                continue

            text = candidate["text"]

            fragment = extract_product_fragment(
                text,
                minimum,
                maximum,
                rng,
            )

            if fragment is None:
                continue

            fragment_length = word_count(fragment)

            if not minimum <= fragment_length <= maximum:
                continue

            if not is_english_text(fragment):
                continue

            if has_residual_source_artifact(fragment):
                continue

            normalized = normalize_for_duplicate_check(fragment)

            if not normalized or normalized in used_normalized:
                continue

            selected.append(
                {
                    "text": fragment,
                    "label": CLASS_TO_LABEL["product_description"],
                    "label_text": "product_description",
                    "source_dataset": source_name,
                    "source_split": source_split,
                    "source_group": None,
                    "original_label": "not_applicable",
                    "text_length_words": fragment_length,
                    "original_text_length_words": word_count(text),
                    "length_bucket": f"{minimum}-{maximum}",
                }
            )

            used_ids.add(unique_id)
            used_normalized.add(normalized)
            bucket_selected += 1

            if bucket_selected >= target_count:
                break

        print(
            f"{source_name} | {minimum}-{maximum} words "
            f"| Selected: {bucket_selected}/{target_count}"
        )

        if bucket_selected < target_count:
            raise RuntimeError(
                f"Not enough product descriptions for {source_name} "
                f"in bucket {minimum}-{maximum}. "
                f"Found {bucket_selected}, needed {target_count}."
            )

    return selected


def build_shopify_candidates():
    print("\nLoading Shopify/product-catalogue")

    dataset = load_dataset(
        "parquet",
        data_files={"train": SHOPIFY_DATA_FILE},
        split="train",
        streaming=True,
    )

    candidates = []
    inspected = 0

    for idx, row in enumerate(dataset.take(SHOPIFY_MAX_ROWS)):
        inspected += 1

        if inspected % 500 == 0:
            print(
                f"Shopify inspected: {inspected} | "
                f"candidates: {len(candidates)}"
            )

        raw_text = safe_text(row.get("product_description"))

        if not raw_text:
            continue

        text = normalize_product_structure(raw_text)

        if not text or word_count(text) < 80:
            continue

        if not is_english_text(text):
            continue

        candidates.append(
            {
                "unique_id": f"shopify_{idx}",
                "text": text,
            }
        )

    print(f"Shopify rows inspected: {inspected}")
    print(f"Shopify candidates >=80 words: {len(candidates)}")

    return candidates


def build_esci_candidates():
    print("\nLoading tasksource/esci")

    dataset = load_dataset(
        "tasksource/esci",
        split="train",
        streaming=True,
    )

    candidates = []
    seen_products = set()
    rows_inspected = 0
    us_rows = 0

    for row in dataset:
        rows_inspected += 1

        if rows_inspected % 5000 == 0:
            print(
                f"ESCI inspected: {rows_inspected} | "
                f"unique US products: {len(seen_products)} | "
                f"candidates: {len(candidates)}"
            )

        if row.get("product_locale") != "us":
            continue

        us_rows += 1
        product_id = row.get("product_id")

        if product_id is None or product_id in seen_products:
            continue

        seen_products.add(product_id)

        title = safe_text(row.get("product_title"))
        description = safe_text(row.get("product_description"))
        bullet = safe_text(row.get("product_bullet_point"))

        # No utilitzem query, esci_label, brand ni color.
        parts = [part for part in (title, description, bullet) if part]
        raw_text = "\n".join(parts)
        text = normalize_product_structure(raw_text)

        if text and word_count(text) >= 80:
            candidates.append(
                {
                    "unique_id": str(product_id),
                    "text": text,
                }
            )

        if len(seen_products) >= ESCI_MAX_UNIQUE_PRODUCTS:
            break

    print(f"ESCI rows inspected: {rows_inspected}")
    print(f"ESCI US rows encountered: {us_rows}")
    print(f"ESCI unique US products: {len(seen_products)}")
    print(f"ESCI candidates >=80 words: {len(candidates)}")

    return candidates

# =============================================================================
# POLICY OR TERMS CLASS
# =============================================================================

def build_online_tos_rows():
    """
    Construeix 200 fragments d'Online Terms of Service:

    - només anglès;
    - 67 / 67 / 66 per bucket;
    - màxim 15 fragments per empresa;
    - sense solapament de frases dins de la mateixa empresa;
    - sense duplicats normalitzats.
    """
    source_name = "joelniklaus/online_terms_of_service"

    print(f"\nLoading {source_name}")

    dataset = load_dataset(
        source_name,
        split="train",
    )

    companies = defaultdict(list)

    for row in dataset:
        if row["language"] != "en":
            continue

        sentence = clean_common_text(row["sentence"])

        if not sentence:
            continue

        companies[row["company"]].append(
            (
                row["line_number"],
                sentence,
            )
        )

    candidates = []
    company_total_words = {}

    for company, items in companies.items():
        items = sorted(items, key=lambda item: item[0])

        sentences = [sentence for _, sentence in items]
        line_numbers = [line_number for line_number, _ in items]
        lengths = [word_count(sentence) for sentence in sentences]

        company_total_words[company] = sum(lengths)

        for start in range(len(sentences)):
            parts = []
            total_words = 0

            for end in range(start, len(sentences)):
                sentence_words = lengths[end]

                if not parts and sentence_words > 200:
                    break

                if total_words + sentence_words > 200:
                    break

                parts.append(sentences[end])
                total_words += sentence_words

                if total_words < 80:
                    continue

                bucket = get_length_bucket(total_words)

                if bucket is None:
                    continue

                candidates.append(
                    {
                        "company": company,
                        "start_index": start,
                        "end_index": end,
                        "start_line": line_numbers[start],
                        "end_line": line_numbers[end],
                        "text": " ".join(parts),
                        "word_count": total_words,
                        "bucket": bucket,
                    }
                )

    print(f"Companies available: {len(companies)}")
    print(f"Candidate fragments: {len(candidates)}")

    rng = random.Random(RANDOM_STATE)

    # Comencem pel bucket més llarg, que és el més restrictiu.
    targets = [
        ("160-200", 66),
        ("120-159", 67),
        ("80-119", 67),
    ]

    selected = []
    selected_intervals = defaultdict(list)
    company_counts = defaultdict(int)
    normalized_selected = set()

    for bucket, target_count in targets:
        bucket_candidates = [
            candidate
            for candidate in candidates
            if candidate["bucket"] == bucket
        ]

        rng.shuffle(bucket_candidates)
        bucket_selected = 0

        for candidate in bucket_candidates:
            company = candidate["company"]

            if company_counts[company] >= MAX_ONLINE_TOS_PER_COMPANY:
                continue

            start = candidate["start_index"]
            end = candidate["end_index"]

            overlap = any(
                intervals_overlap(
                    start,
                    end,
                    selected_start,
                    selected_end,
                )
                for selected_start, selected_end
                in selected_intervals[company]
            )

            if overlap:
                continue

            normalized = normalize_for_duplicate_check(candidate["text"])

            if (
                not normalized
                or normalized in normalized_selected
            ):
                continue

            selected.append(candidate)
            selected_intervals[company].append((start, end))
            company_counts[company] += 1
            normalized_selected.add(normalized)
            bucket_selected += 1

            if bucket_selected >= target_count:
                break

        print(
            f"Selecting {source_name} | {bucket} words "
            f"| Selected: {bucket_selected}/{target_count}"
        )

        if bucket_selected < target_count:
            raise RuntimeError(
                f"Not enough non-overlapping Online ToS fragments "
                f"for bucket {bucket}. Found {bucket_selected}, "
                f"needed {target_count}."
            )

    rows = []

    for candidate in selected:
        company = candidate["company"]

        rows.append(
            {
                "text": candidate["text"],
                "label": CLASS_TO_LABEL["policy_or_terms"],
                "label_text": "policy_or_terms",
                "source_dataset": source_name,
                "source_split": "train",
                "source_group": company,
                "original_label": "not_applicable",
                "text_length_words": candidate["word_count"],
                "original_text_length_words": company_total_words[company],
                "length_bucket": candidate["bucket"],
            }
        )

    print(f"Selected Online ToS rows: {len(rows)}")
    print(f"Companies represented: {len(company_counts)}")
    print(f"Maximum fragments/company: {max(company_counts.values())}")

    return rows


def build_policy_or_terms_class():
    print("\n" + "=" * 80)
    print("BUILDING CLASS: policy_or_terms")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # SOURCE A: Online Terms of Service
    # -------------------------------------------------------------------------

    online_tos_rows = build_online_tos_rows()

    # -------------------------------------------------------------------------
    # SOURCE B: Privacy Glue Policy Detection
    # -------------------------------------------------------------------------

    print("\nLoading chenghao/tos_pp_dataset")

    privacy_dataset = load_dataset(
        "chenghao/tos_pp_dataset",
        "privacy_glue__policy_detection",
        split="train",
    )

    privacy_rows = sample_source_by_length(
        dataset=privacy_dataset,
        text_column="document",
        source_dataset="chenghao/tos_pp_dataset",
        source_split="train",
        cleaner=clean_privacy_glue_document,
        label_text="policy_or_terms",
        seed=RANDOM_STATE + 4000,
        original_label="is_policy",
    )

    return online_tos_rows + privacy_rows



# =============================================================================
# PRODUCT DESCRIPTION CLASS
# =============================================================================

def build_product_description_class():
    print("\n" + "=" * 80)
    print("BUILDING CLASS: product_description")
    print("=" * 80)

    shopify_candidates = build_shopify_candidates()

    shopify_rows = select_product_200(
        candidates=shopify_candidates,
        source_name="Shopify/product-catalogue",
        source_split="train",
        seed=RANDOM_STATE + 5000,
    )

    esci_candidates = build_esci_candidates()

    esci_rows = select_product_200(
        candidates=esci_candidates,
        source_name="tasksource/esci",
        source_split="train",
        seed=RANDOM_STATE + 6000,
    )

    return shopify_rows + esci_rows


# =============================================================================
# COMPLAINT CLASS
# =============================================================================

def build_financial_complaint_rows():
    """
    Selecciona 200 consumer-finance complaints de WillisBack/CFPB
    mantenint les tres franges de longitud.
    """
    source_name = "WillisBack/dataset-financial-user-claim"

    print(f"\nLoading {source_name}")

    dataset = load_dataset(
        source_name,
        split="train",
    )

    label_feature = dataset.features.get("label")

    selected_rows = []
    used_indices = set()
    used_normalized = set()

    for bucket_id, (minimum, maximum, target_count) in enumerate(LENGTH_BUCKETS):
        rng = random.Random(RANDOM_STATE + 7000 + bucket_id)

        indices = list(range(len(dataset)))
        rng.shuffle(indices)

        bucket_selected = 0

        for idx in indices:
            if idx in used_indices:
                continue

            row = dataset[idx]
            text = clean_financial_complaint(row.get("text"))

            if not text:
                continue

            original_length = word_count(text)

            if original_length < minimum:
                continue

            fragment = extract_random_complaint_fragment(
                text,
                minimum,
                maximum,
                rng,
            )

            if fragment is None:
                continue

            fragment_length = word_count(fragment)

            if not minimum <= fragment_length <= maximum:
                continue

            if not is_english_text(fragment):
                continue

            normalized = normalize_for_duplicate_check(fragment)

            if not normalized or normalized in used_normalized:
                continue

            raw_label = row.get("label")

            try:
                original_label = label_feature.int2str(int(raw_label))
            except Exception:
                original_label = str(raw_label)

            selected_rows.append(
                {
                    "text": fragment,
                    "label": CLASS_TO_LABEL["complaint"],
                    "label_text": "complaint",
                    "source_dataset": source_name,
                    "source_split": "train",
                    "source_group": None,
                    "original_label": original_label,
                    "text_length_words": fragment_length,
                    "original_text_length_words": original_length,
                    "length_bucket": f"{minimum}-{maximum}",
                }
            )

            used_indices.add(idx)
            used_normalized.add(normalized)
            bucket_selected += 1

            if bucket_selected >= target_count:
                break

        print(
            f"{source_name} | {minimum}-{maximum} words "
            f"| Selected: {bucket_selected}/{target_count}"
        )

        if bucket_selected < target_count:
            raise RuntimeError(
                f"Not enough financial complaint samples in "
                f"bucket {minimum}-{maximum}. "
                f"Found {bucket_selected}, needed {target_count}."
            )

    label_counts = pd.Series(
        [row["original_label"] for row in selected_rows]
    ).value_counts()

    print("\nFinancial complaint original-label distribution:")
    print(label_counts)

    return selected_rows


def build_yelp_complaint_rows():
    """
    Carrega la selecció auditada de 200 fragments Yelp.

    Aquest fitxer és un artefacte d'anotació del dataset i s'ha de
    conservar a data/processed per garantir la reproduïbilitat.
    """
    print(f"\nLoading Yelp selected complaints from:\n{YELP_SELECTED_PATH}")

    if not os.path.exists(YELP_SELECTED_PATH):
        raise FileNotFoundError(
            "Missing Yelp selection file. Expected:\n"
            f"{YELP_SELECTED_PATH}"
        )

    df = pd.read_csv(YELP_SELECTED_PATH)

    required_columns = {
        "text",
        "word_count",
        "length_bucket",
        "source_dataset",
        "source_split",
        "original_label",
        "assistant_label",
        "needs_human_review",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Yelp selection is missing columns: {sorted(missing)}"
        )

    if len(df) != 200:
        raise RuntimeError(
            f"Expected 200 Yelp complaints, found {len(df)}."
        )

    if not (df["assistant_label"] == "complaint").all():
        raise RuntimeError(
            "Yelp selection contains rows not labelled as complaint."
        )

    review_flags = (
        df["needs_human_review"]
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )

    if review_flags.any():
        raise RuntimeError(
            "Yelp selection still contains rows marked for human review."
        )

    expected_bucket_counts = {
        "80-119": 67,
        "120-159": 67,
        "160-200": 66,
    }

    bucket_counts = df["length_bucket"].value_counts().to_dict()

    for bucket, expected in expected_bucket_counts.items():
        if bucket_counts.get(bucket, 0) != expected:
            raise RuntimeError(
                f"Yelp bucket {bucket}: expected {expected}, "
                f"found {bucket_counts.get(bucket, 0)}."
            )

    rows = []

    for _, row in df.iterrows():
        text = clean_common_text(row["text"])
        length = word_count(text)

        if length != int(row["word_count"]):
            raise RuntimeError(
                "Yelp text length changed after loading/cleaning."
            )

        rows.append(
            {
                "text": text,
                "label": CLASS_TO_LABEL["complaint"],
                "label_text": "complaint",
                "source_dataset": "Yelp/yelp_review_full",
                "source_split": str(row["source_split"]),
                "source_group": None,
                "original_label": str(row["original_label"]),
                "text_length_words": length,
                "original_text_length_words": None,
                "length_bucket": str(row["length_bucket"]),
            }
        )

    print(f"Selected Yelp complaint rows: {len(rows)}")

    return rows


def build_complaint_class():
    print("\n" + "=" * 80)
    print("BUILDING CLASS: complaint")
    print("=" * 80)

    financial_rows = build_financial_complaint_rows()
    yelp_rows = build_yelp_complaint_rows()

    return financial_rows + yelp_rows

# =============================================================================
# VALIDATION
# =============================================================================

def validate_debug_dataset(df):
    print("\n" + "=" * 80)
    print("VALIDATION")
    print("=" * 80)

    print(f"\nRows: {len(df)}")

    print("\nClass distribution:")
    print(df["label_text"].value_counts())

    print("\nSource distribution:")
    print(df["source_dataset"].value_counts())

    print("\nLength bucket distribution:")
    print(
        pd.crosstab(
            df["source_dataset"],
            df["length_bucket"],
        )
    )

    print("\nLength statistics:")
    print(
        df.groupby("source_dataset")["text_length_words"]
        .describe()
    )

    exact_duplicates = df["text"].duplicated().sum()

    normalized = df["text"].apply(normalize_for_duplicate_check)
    normalized_duplicates = normalized.duplicated().sum()

    print(f"\nExact duplicates: {exact_duplicates}")
    print(f"Normalized duplicates: {normalized_duplicates}")

    # Total
    if len(df) != 2000:
        raise RuntimeError(
            f"Expected 2000 rows, found {len(df)}."
        )

    # Classes
    expected_classes = {
        "complaint": 400,
        "job_posting": 400,
        "news": 400,
        "policy_or_terms": 400,
        "product_description": 400,
    }

    class_counts = df["label_text"].value_counts()

    for label_text, expected_count in expected_classes.items():
        actual_count = class_counts.get(label_text, 0)

        if actual_count != expected_count:
            raise RuntimeError(
                f"{label_text}: expected {expected_count}, "
                f"found {actual_count}."
            )

    # Sources
    source_counts = df["source_dataset"].value_counts()

    if len(source_counts) != 10:
        raise RuntimeError(
            f"Expected 10 sources, found {len(source_counts)}."
        )

    if not all(count == 200 for count in source_counts):
        raise RuntimeError(
            "Each source must contain exactly 200 rows."
        )

    # Duplicates
    if exact_duplicates > 0 or normalized_duplicates > 0:
        raise RuntimeError("Duplicates detected.")

    # Length
    if not df["text_length_words"].between(80, 200).all():
        raise RuntimeError("Invalid text lengths detected.")

    # Exact bucket distribution per source
    expected_bucket_counts = {
        "80-119": 67,
        "120-159": 67,
        "160-200": 66,
    }

    for source, source_df in df.groupby("source_dataset"):
        bucket_counts = source_df["length_bucket"].value_counts()

        for bucket, expected_count in expected_bucket_counts.items():
            actual_count = bucket_counts.get(bucket, 0)

            if actual_count != expected_count:
                raise RuntimeError(
                    f"{source}: bucket {bucket} expected "
                    f"{expected_count}, found {actual_count}."
                )

    # CFPB anonymization markers must not survive cleaning.
    financial_complaints = df[
        df["source_dataset"]
        == "WillisBack/dataset-financial-user-claim"
    ]

    if financial_complaints["text"].str.contains(
        r"\bX{2,}\b",
        regex=True,
        case=False,
    ).any():
        raise RuntimeError(
            "Residual CFPB anonymization markers detected."
        )

    # Online ToS company controls
    online_tos = df[
        df["source_dataset"]
        == "joelniklaus/online_terms_of_service"
    ]

    company_counts = online_tos["source_group"].dropna().value_counts()

    print("\nOnline ToS company distribution:")
    print(company_counts)

    if len(company_counts) != 20:
        raise RuntimeError(
            f"Expected all 20 Online ToS companies to be represented, "
            f"found {len(company_counts)}."
        )

    if company_counts.max() > MAX_ONLINE_TOS_PER_COMPANY:
        raise RuntimeError(
            "Online ToS company limit exceeded."
        )

    print("\nValidation passed.")


# =============================================================================
# SUMMARY
# =============================================================================

def save_summary(df):
    lines = []

    lines.append(
        "COMPOSITE BUSINESS DOCS V0.3 - FINAL\n"
    )
    lines.append(f"Random state: {RANDOM_STATE}\n")
    lines.append(f"Total rows: {len(df)}\n")

    lines.append("\nClass distribution:\n")
    lines.append(df["label_text"].value_counts().to_string())

    lines.append("\n\nSource distribution:\n")
    lines.append(df["source_dataset"].value_counts().to_string())

    lines.append("\n\nLength bucket distribution:\n")
    lines.append(
        pd.crosstab(
            df["source_dataset"],
            df["length_bucket"],
        ).to_string()
    )

    lines.append("\n\nLength statistics:\n")
    lines.append(
        df.groupby("source_dataset")["text_length_words"]
        .describe()
        .to_string()
    )

    normalized = df["text"].apply(normalize_for_duplicate_check)

    lines.append("\n\nDuplicate checks:\n")
    lines.append(
        f"Exact duplicates: {df['text'].duplicated().sum()}\n"
        f"Normalized duplicates: {normalized.duplicated().sum()}"
    )

    online_tos = df[
        df["source_dataset"]
        == "joelniklaus/online_terms_of_service"
    ]

    lines.append("\n\nOnline ToS company distribution:\n")
    lines.append(
        online_tos["source_group"]
        .dropna()
        .value_counts()
        .to_string()
    )

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs("data/processed", exist_ok=True)

    rows = (
        build_complaint_class()
        + build_job_posting_class()
        + build_news_class()
        + build_policy_or_terms_class()
        + build_product_description_class()
    )

    df = pd.DataFrame(rows)

    df = (
        df.sample(
            frac=1,
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    validate_debug_dataset(df)

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )

    save_summary(df)

    print("\n" + "=" * 80)
    print("OUTPUT")
    print("=" * 80)

    print(f"\nDataset saved to:\n{OUTPUT_PATH}")
    print(f"\nSummary saved to:\n{SUMMARY_PATH}")


if __name__ == "__main__":
    main()
