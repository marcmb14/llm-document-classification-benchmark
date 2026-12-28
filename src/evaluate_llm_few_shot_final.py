import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)


TEST_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_test.csv"
)

VALIDATION_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_validation.csv"
)

FEWSHOT_PATH = (
    "data/processed/"
    "fewshot_examples_5shot_seed42.csv"
)

API_URL = (
    "http://127.0.0.1:8080/"
    "v1/chat/completions"
)

RANDOM_STATE = 42

VALID_LABELS = [
    "complaint",
    "job_posting",
    "news",
    "policy_or_terms",
    "product_description",
]


SYSTEM_PROMPT = """You are a document classification system.

Classify each business document into exactly one of these categories:

complaint: a customer complaint or grievance about a product, service, company, or financial issue.

job_posting: a job advertisement or description of an employment position.

news: a journalistic news article about companies, markets, economics, or business events.

policy_or_terms: terms of service, privacy policy, legal conditions, or similar policy text.

product_description: a commercial description of a product and its characteristics.

Return only the class label.

Valid labels:
complaint
job_posting
news
policy_or_terms
product_description"""


def normalize_output(raw_output):
    return (
        raw_output
        .strip()
        .lower()
        .rstrip(".")
    )


def prepare_fewshot_examples(fewshot_df):

    required_columns = {
        "text",
        "label_text",
    }

    missing = (
        required_columns
        - set(fewshot_df.columns)
    )

    if missing:
        raise ValueError(
            "Falten columnes al fitxer few-shot: "
            f"{sorted(missing)}"
        )

    if len(fewshot_df) != len(VALID_LABELS):
        raise ValueError(
            "El protocol 5-shot requereix exactament "
            f"{len(VALID_LABELS)} exemples, però se n'han "
            f"trobat {len(fewshot_df)}."
        )

    label_counts = (
        fewshot_df["label_text"]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    for label in VALID_LABELS:
        if label_counts.get(label, 0) != 1:
            raise ValueError(
                "El protocol 5-shot requereix exactament "
                f"un exemple de la classe '{label}'."
            )

    unexpected_labels = (
        set(label_counts)
        - set(VALID_LABELS)
    )

    if unexpected_labels:
        raise ValueError(
            "S'han trobat etiquetes no previstes al fitxer "
            f"few-shot: {sorted(unexpected_labels)}"
        )

    if "split" in fewshot_df.columns:
        splits = set(
            fewshot_df["split"]
            .astype(str)
            .str.lower()
        )

        if splits != {"train"}:
            raise ValueError(
                "Tots els exemples few-shot han de procedir "
                f"de train. Splits detectats: {sorted(splits)}"
            )

    examples = []

    # L'ordre queda congelat segons VALID_LABELS i és
    # idèntic per a tots els models.
    for label in VALID_LABELS:
        row = (
            fewshot_df[
                fewshot_df["label_text"]
                .astype(str)
                == label
            ]
            .iloc[0]
        )

        examples.append(
            {
                "label": label,
                "text": str(row["text"]),
                "source_dataset": (
                    str(row["source_dataset"])
                    if "source_dataset"
                    in fewshot_df.columns
                    else ""
                ),
            }
        )

    return examples


def build_messages(text, fewshot_examples):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    for example in fewshot_examples:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Document:\n\n"
                    + example["text"]
                ),
            }
        )

        messages.append(
            {
                "role": "assistant",
                "content": example["label"],
            }
        )

    messages.append(
        {
            "role": "user",
            "content": (
                "Document:\n\n"
                + text
            ),
        }
    )

    return messages


def classify_document(
    session,
    text,
    fewshot_examples,
):

    payload = {
        "messages": build_messages(
            text,
            fewshot_examples,
        ),
        "temperature": 0,
        "seed": RANDOM_STATE,
        "max_tokens": 20,
    }

    start = time.perf_counter()

    response = session.post(
        API_URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    elapsed = (
        time.perf_counter()
        - start
    )

    data = response.json()

    raw_output = (
        data["choices"][0]
        ["message"]["content"]
    )

    normalized = normalize_output(
        raw_output
    )

    valid = (
        normalized in VALID_LABELS
    )

    prediction = (
        normalized
        if valid
        else "__invalid__"
    )

    usage = data.get(
        "usage",
        {},
    )

    return {
        "raw_output": raw_output,
        "prediction_text": prediction,
        "valid_output": valid,
        "time_seconds": elapsed,
        "prompt_tokens": usage.get(
            "prompt_tokens"
        ),
        "completion_tokens": usage.get(
            "completion_tokens"
        ),
        "total_tokens": usage.get(
            "total_tokens"
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-tag",
        required=True,
    )

    parser.add_argument(
        "--model-name",
        required=True,
    )

    args = parser.parse_args()

    model_tag = args.model_tag
    model_name = args.model_name

    predictions_path = Path(
        "results/predictions/"
        f"{model_tag}_5shot_"
        "final_test_predictions.csv"
    )

    confusion_path = Path(
        "results/"
        f"{model_tag}_5shot_"
        "final_confusion_matrix.csv"
    )

    per_source_path = Path(
        "results/"
        f"{model_tag}_5shot_"
        "final_per_source.csv"
    )

    summary_path = Path(
        "results/"
        f"{model_tag}_5shot_"
        "final_summary.txt"
    )

    test_df = pd.read_csv(
        TEST_PATH
    )

    validation_df = pd.read_csv(
        VALIDATION_PATH
    )

    fewshot_df = pd.read_csv(
        FEWSHOT_PATH
    )

    fewshot_examples = (
        prepare_fewshot_examples(
            fewshot_df
        )
    )

    fewshot_sha256 = (
        hashlib.sha256(
            Path(FEWSHOT_PATH).read_bytes()
        )
        .hexdigest()
    )

    print("=" * 80)
    print(
        f"FINAL 5-SHOT LLM BENCHMARK — "
        f"{model_name}"
    )
    print("=" * 80)

    print()
    print(
        f"Test documents : "
        f"{len(test_df)}"
    )

    print(
        f"Endpoint       : "
        f"{API_URL}"
    )

    print(
        "Temperature    : 0"
    )

    print(
        f"Seed           : "
        f"{RANDOM_STATE}"
    )

    print(
        "Max tokens     : 20"
    )

    print(
        "Few-shot       : 5 examples "
        "(1 per class)"
    )

    print(
        f"Few-shot file  : {FEWSHOT_PATH}"
    )

    print(
        f"Few-shot SHA256: {fewshot_sha256}"
    )

    print()

    print("Frozen few-shot examples:")

    for example in fewshot_examples:
        source = example["source_dataset"]
        source_text = (
            f" | source={source}"
            if source
            else ""
        )

        print(
            f"  {example['label']}"
            f"{source_text}"
        )

    print()


    # -------------------------------------------------------------
    # SERVER CONNECTION
    # -------------------------------------------------------------

    session = requests.Session()

    print("=" * 80)
    print("WARM-UP")
    print("=" * 80)

    # Utilitzem el document de validation amb més paraules
    # per comprovar el context del prompt 5-shot abans del test.
    if "text_length_words" in validation_df.columns:
        warmup_row = (
            validation_df[
                "text_length_words"
            ]
            .astype(float)
            .idxmax()
        )
    else:
        warmup_row = 0

    warmup_text = str(
        validation_df.loc[
            warmup_row,
            "text",
        ]
    )

    warmup = classify_document(
        session,
        warmup_text,
        fewshot_examples,
    )

    print(
        "Warm-up prediction : "
        f"{warmup['prediction_text']}"
    )

    print(
        "Warm-up time       : "
        f"{warmup['time_seconds']:.2f} s"
    )

    print(
        "Warm-up prompt tok.: "
        f"{warmup['prompt_tokens']}"
    )

    print()
    print(
        "Warm-up is excluded "
        "from final timing."
    )

    print()


    # -------------------------------------------------------------
    # FINAL TEST
    # -------------------------------------------------------------

    print("=" * 80)
    print("FINAL TEST")
    print("=" * 80)

    print()

    rows = []

    total_start = time.perf_counter()

    total_documents = len(
        test_df
    )

    for i, row in test_df.iterrows():

        result = classify_document(
            session,
            str(row["text"]),
            fewshot_examples,
        )

        true_label = str(
            row["label_text"]
        )

        result["correct"] = (
            result["prediction_text"]
            == true_label
        )

        result[
            "true_label"
        ] = true_label

        rows.append(
            result
        )

        completed = i + 1

        if (
            completed % 10 == 0
            or completed == total_documents
        ):

            elapsed_total = (
                time.perf_counter()
                - total_start
            )

            mean_so_far = (
                elapsed_total
                / completed
            )

            remaining = (
                total_documents
                - completed
            )

            eta_minutes = (
                mean_so_far
                * remaining
                / 60
            )

            correct_so_far = sum(
                r["correct"]
                for r in rows
            )

            invalid_so_far = sum(
                not r["valid_output"]
                for r in rows
            )

            print(
                f"[{completed:3d}/"
                f"{total_documents}] "
                f"correct={correct_so_far} "
                f"invalid={invalid_so_far} "
                f"last={result['time_seconds']:.2f}s "
                f"ETA={eta_minutes:.1f} min"
            )


    total_inference_time = (
        time.perf_counter()
        - total_start
    )


    # -------------------------------------------------------------
    # BUILD RESULT DATAFRAME
    # -------------------------------------------------------------

    result_df = test_df.copy()

    result_df[
        "prediction_text"
    ] = [
        r["prediction_text"]
        for r in rows
    ]

    result_df[
        "raw_output"
    ] = [
        r["raw_output"]
        for r in rows
    ]

    result_df[
        "valid_output"
    ] = [
        r["valid_output"]
        for r in rows
    ]

    result_df[
        "correct"
    ] = [
        r["correct"]
        for r in rows
    ]

    result_df[
        "time_seconds"
    ] = [
        r["time_seconds"]
        for r in rows
    ]

    result_df[
        "prompt_tokens"
    ] = [
        r["prompt_tokens"]
        for r in rows
    ]

    result_df[
        "completion_tokens"
    ] = [
        r["completion_tokens"]
        for r in rows
    ]

    result_df[
        "total_tokens"
    ] = [
        r["total_tokens"]
        for r in rows
    ]

    result_df[
        "model_name"
    ] = model_name

    result_df[
        "evaluation_regime"
    ] = "5-shot generative (1 example per class)"


    true_labels = (
        result_df["label_text"]
        .astype(str)
        .tolist()
    )

    predictions = (
        result_df["prediction_text"]
        .astype(str)
        .tolist()
    )


    # -------------------------------------------------------------
    # METRICS
    # -------------------------------------------------------------

    accuracy = accuracy_score(
        true_labels,
        predictions,
    )

    macro_f1 = f1_score(
        true_labels,
        predictions,
        labels=VALID_LABELS,
        average="macro",
        zero_division=0,
    )

    micro_f1 = f1_score(
        true_labels,
        predictions,
        average="micro",
        zero_division=0,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            true_labels,
            predictions,
        )
    )

    invalid_outputs = (
        ~result_df["valid_output"]
    ).sum()

    report = classification_report(
        true_labels,
        predictions,
        labels=VALID_LABELS,
        target_names=VALID_LABELS,
        digits=4,
        zero_division=0,
    )


    print()
    print("=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    print()

    print(
        f"Accuracy          : "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro-F1          : "
        f"{macro_f1:.4f}"
    )

    print(
        f"Micro-F1          : "
        f"{micro_f1:.4f}"
    )

    print(
        f"Balanced accuracy : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"Invalid outputs   : "
        f"{invalid_outputs}"
    )

    print()

    print(
        "Classification report:"
    )

    print()

    print(report)


    # -------------------------------------------------------------
    # EFFICIENCY
    # -------------------------------------------------------------

    mean_time = (
        total_inference_time
        / len(result_df)
    )

    throughput = (
        len(result_df)
        / total_inference_time
    )

    median_time = (
        result_df[
            "time_seconds"
        ].median()
    )

    print("=" * 80)
    print("EFFICIENCY")
    print("=" * 80)

    print(
        f"Inference time      : "
        f"{total_inference_time:.2f} s"
    )

    print(
        f"Average time/doc    : "
        f"{mean_time:.4f} s"
    )

    print(
        f"Median time/doc     : "
        f"{median_time:.4f} s"
    )

    print(
        f"Documents/second    : "
        f"{throughput:.4f}"
    )


    # -------------------------------------------------------------
    # PER-SOURCE RESULTS
    # -------------------------------------------------------------

    per_source_rows = []

    for source, group in (
        result_df.groupby(
            "source_dataset"
        )
    ):

        per_source_rows.append(
            {
                "source_dataset": source,
                "documents": len(group),
                "accuracy": (
                    group["correct"]
                    .mean()
                ),
                "invalid_outputs": (
                    ~group[
                        "valid_output"
                    ]
                ).sum(),
                "mean_time_seconds": (
                    group[
                        "time_seconds"
                    ]
                    .mean()
                ),
            }
        )


    per_source_df = pd.DataFrame(
        per_source_rows
    ).sort_values(
        "source_dataset"
    )


    print()
    print("=" * 80)
    print("PER-SOURCE ACCURACY")
    print("=" * 80)

    print()

    print(
        per_source_df[
            [
                "source_dataset",
                "documents",
                "accuracy",
            ]
        ].to_string(
            index=False
        )
    )


    # -------------------------------------------------------------
    # CONFUSION MATRIX
    # -------------------------------------------------------------

    confusion_columns = (
        VALID_LABELS
        + ["__invalid__"]
    )

    confusion_df = pd.crosstab(
        result_df["label_text"],
        result_df[
            "prediction_text"
        ],
    )

    confusion_df = (
        confusion_df
        .reindex(
            index=VALID_LABELS,
            columns=confusion_columns,
            fill_value=0,
        )
    )


    # -------------------------------------------------------------
    # SAVE
    # -------------------------------------------------------------

    predictions_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        predictions_path,
        index=False,
    )

    confusion_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    confusion_df.to_csv(
        confusion_path
    )

    per_source_df.to_csv(
        per_source_path,
        index=False,
    )


    summary = f"""
FINAL 5-SHOT GENERATIVE LLM BENCHMARK

Model:
{model_name}

Model tag:
{model_tag}

Test documents:
{len(result_df)}

Temperature:
0

Seed:
{RANDOM_STATE}

Max output tokens:
20

Few-shot protocol:
5 labelled examples in total, 1 per class

Few-shot examples file:
{FEWSHOT_PATH}

Few-shot examples SHA-256:
{fewshot_sha256}

Few-shot examples:
{chr(10).join(
    f"- {example['label']} | source={example['source_dataset']}"
    for example in fewshot_examples
)}

SYSTEM PROMPT

{SYSTEM_PROMPT}

FINAL TEST

Accuracy:
{accuracy:.6f}

Macro-F1:
{macro_f1:.6f}

Micro-F1:
{micro_f1:.6f}

Balanced accuracy:
{balanced_accuracy:.6f}

Invalid outputs:
{invalid_outputs}

EFFICIENCY

Inference time:
{total_inference_time:.6f} s

Average time/document:
{mean_time:.6f} s

Median time/document:
{median_time:.6f} s

Documents/second:
{throughput:.6f}

CLASSIFICATION REPORT

{report}

PER-SOURCE RESULTS

{per_source_df.to_string(index=False)}
""".strip()


    summary_path.write_text(
        summary,
        encoding="utf-8",
    )


    print()
    print("=" * 80)
    print("FILES SAVED")
    print("=" * 80)

    print(predictions_path)
    print(confusion_path)
    print(per_source_path)
    print(summary_path)

    print()
    print(
        "FINAL 5-SHOT "
        "BENCHMARK COMPLETED."
    )


if __name__ == "__main__":
    main()