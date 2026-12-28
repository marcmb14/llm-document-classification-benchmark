import os
import random
import re

import pandas as pd
from datasets import load_dataset
from langdetect import detect, DetectorFactory, LangDetectException

from build_dataset_v03 import (
    clean_common_text,
    normalize_for_duplicate_check,
    word_count,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42
DetectorFactory.seed = RANDOM_STATE

SHOPIFY_DATA_FILE = (
    "hf://datasets/Shopify/product-catalogue/"
    "data/train-00000-of-00015.parquet"
)

SHOPIFY_MAX_ROWS = 5000
ESCI_MAX_UNIQUE_PRODUCTS = 5000

PRODUCT_SELECTION_OUTPUT_PATH = (
    "data/processed/"
    "v03_product_feasibility_selected_cleaned.csv"
)

LENGTH_BUCKETS = [
    (80, 119, 67),
    (120, 159, 67),
    (160, 200, 66),
]


# =============================================================================
# COMMON HELPERS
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


def is_english(text):
    if word_count(text) < 20:
        return False

    try:
        return detect(text[:2000]) == "en"
    except LangDetectException:
        return False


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
    Elimina seccions clarament alienes a la descripció del producte
    quan apareixen com a boilerplate de botiga/política.

    No eliminem garanties o informació comercial normal del producte;
    només capçaleres fortes que introdueixen política o SEO explícit.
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
            cut_positions.append(
                match.start()
            )

    if cut_positions:
        text = text[:min(cut_positions)]

    return text.strip()


def has_residual_source_artifact(text):
    """
    Rebutja fragments amb CSS o metadades internes molt específiques
    que podrien actuar com a pista de font.
    """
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

    if any(
        marker in lowered
        for marker in css_markers
    ):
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


# =============================================================================
# PRODUCT STRUCTURE / FRAGMENTATION
# =============================================================================

def normalize_product_structure(text):
    """
    Conserva estructura útil de listings de producte abans de la neteja comuna.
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

    # Alguns catàlegs contenen CSS cru fora d'etiquetes <style>.
    text = remove_residual_css(
        text
    )

    # Conservem separadors estructurals abans d'eliminar HTML.
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"</(?:p|div|li|ul|ol|h[1-6])>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    # Bullets i Markdown senzill.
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

    text = clean_common_text(
        " ".join(normalized_units)
    )

    # Eliminem únicament seccions fortes de política/SEO que no
    # descriuen el producte i poden contaminar policy_or_terms.
    text = truncate_strong_commerce_boilerplate(
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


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


# =============================================================================
# GENERIC SELECTION
# =============================================================================

def select_200(candidates, source_name, seed):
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

            # La detecció d'idioma sobre el document complet no és
            # suficient per textos multilingües. Validem també el
            # fragment final que realment rebrà el model.
            if not is_english(fragment):
                continue

            if has_residual_source_artifact(
                fragment
            ):
                continue

            normalized = normalize_for_duplicate_check(fragment)

            if not normalized or normalized in used_normalized:
                continue

            selected.append(
                {
                    "unique_id": unique_id,
                    "text": fragment,
                    "word_count": fragment_length,
                    "original_word_count": word_count(text),
                    "bucket": f"{minimum}-{maximum}",
                }
            )

            used_ids.add(unique_id)
            used_normalized.add(normalized)
            bucket_selected += 1

            if bucket_selected >= target_count:
                break

        print(
            f"{source_name} {minimum}-{maximum}: "
            f"{bucket_selected}/{target_count}"
        )

        if bucket_selected < target_count:
            return selected

    return selected


# =============================================================================
# SHOPIFY
# =============================================================================

def build_shopify_candidates():
    print("\n" + "=" * 80)
    print("SOURCE A: Shopify/product-catalogue")
    print("=" * 80)

    dataset = load_dataset(
        "parquet",
        data_files={"train": SHOPIFY_DATA_FILE},
        split="train",
        streaming=True,
    )

    candidates = []
    inspected = 0
    english = 0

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

        # Langdetect només sobre textos que ja compleixen longitud mínima.
        if not is_english(text):
            continue

        english += 1

        candidates.append(
            {
                "unique_id": f"shopify_{idx}",
                "text": text,
            }
        )

    print(f"\nRows inspected: {inspected}")
    print(f"English descriptions >=80 words: {english}")
    print(f"Candidates >=80 words: {len(candidates)}")

    return candidates


# =============================================================================
# ESCI
# =============================================================================

def build_esci_candidates():
    print("\n" + "=" * 80)
    print("SOURCE B: tasksource/esci")
    print("=" * 80)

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

        # Intencionadament NO utilitzem query, esci_label, brand ni color.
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

    print(f"\nRows inspected: {rows_inspected}")
    print(f"US rows encountered: {us_rows}")
    print(f"Unique US products: {len(seen_products)}")
    print(f"Candidates >=80 words: {len(candidates)}")

    return candidates


# =============================================================================
# SUMMARY / SAVE
# =============================================================================

def print_selection_summary(name, selected):
    print("\n" + "-" * 80)
    print(f"{name} FINAL SELECTION")
    print("-" * 80)

    print(f"\nSelected rows: {len(selected)}")

    bucket_counts = {
        bucket: sum(row["bucket"] == bucket for row in selected)
        for bucket in ("80-119", "120-159", "160-200")
    }

    print("\nBucket distribution:")
    for bucket in ("80-119", "120-159", "160-200"):
        print(f"{bucket}: {bucket_counts[bucket]}")

    lengths = [row["word_count"] for row in selected]

    if lengths:
        print("\nLength:")
        print(f"Min: {min(lengths)}")
        print(f"Mean: {sum(lengths) / len(lengths):.2f}")
        print(f"Max: {max(lengths)}")

    texts = [row["text"] for row in selected]
    exact_duplicates = len(texts) - len(set(texts))

    normalized = [
        normalize_for_duplicate_check(text)
        for text in texts
    ]
    normalized_duplicates = len(normalized) - len(set(normalized))

    print(f"\nExact duplicates: {exact_duplicates}")
    print(f"Normalized duplicates: {normalized_duplicates}")


def save_selected_products(shopify_selected, esci_selected):
    product_rows = []

    for row in shopify_selected:
        product_rows.append(
            {
                **row,
                "source_dataset": "Shopify/product-catalogue",
            }
        )

    for row in esci_selected:
        product_rows.append(
            {
                **row,
                "source_dataset": "tasksource/esci",
            }
        )

    product_df = pd.DataFrame(product_rows)

    os.makedirs(
        os.path.dirname(PRODUCT_SELECTION_OUTPUT_PATH),
        exist_ok=True,
    )

    product_df.to_csv(
        PRODUCT_SELECTION_OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )

    print(
        f"\nSelected product samples saved to:\n"
        f"{PRODUCT_SELECTION_OUTPUT_PATH}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    shopify_candidates = build_shopify_candidates()
    shopify_selected = select_200(
        candidates=shopify_candidates,
        source_name="Shopify",
        seed=RANDOM_STATE + 5000,
    )
    print_selection_summary("SHOPIFY", shopify_selected)

    esci_candidates = build_esci_candidates()
    esci_selected = select_200(
        candidates=esci_candidates,
        source_name="ESCI",
        seed=RANDOM_STATE + 6000,
    )
    print_selection_summary("ESCI", esci_selected)

    print("\n" + "=" * 80)
    print("FINAL PRODUCT FEASIBILITY")
    print("=" * 80)
    print(f"\nShopify selected: {len(shopify_selected)}")
    print(f"ESCI selected: {len(esci_selected)}")

    # Guardem sempre el que s'ha seleccionat per poder auditar-ho offline.
    save_selected_products(
        shopify_selected,
        esci_selected,
    )

    if len(shopify_selected) == 200 and len(esci_selected) == 200:
        print("\nPRODUCT SOURCES FEASIBLE.")
    else:
        print("\nPRODUCT SOURCES NEED FURTHER ADJUSTMENT.")


if __name__ == "__main__":
    main()
