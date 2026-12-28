import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import pipeline


MODEL_NAME = "facebook/bart-large-mnli"

TEST_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_test.csv"
)

PREDICTIONS_PATH = Path(
    "results/predictions/"
    "bart_large_mnli_final_test_predictions.csv"
)

CONFUSION_PATH = Path(
    "results/"
    "bart_large_mnli_final_confusion_matrix.csv"
)

SUMMARY_PATH = Path(
    "results/"
    "bart_large_mnli_final_summary.txt"
)

PER_SOURCE_PATH = Path(
    "results/"
    "bart_large_mnli_final_per_source.csv"
)

BATCH_SIZE = 8


# ---------------------------------------------------------------------
# FROZEN CONFIGURATION
# ---------------------------------------------------------------------

LABEL_MAPPING = {
    "complaint": "a customer complaint",
    "job_posting": "a job posting",
    "news": "a business news article",
    "policy_or_terms": "a policy or terms of service document",
    "product_description": "a product description",
}

HYPOTHESIS_TEMPLATE = (
    "This business document is {}."
)


# ---------------------------------------------------------------------
# LOAD TEST
# ---------------------------------------------------------------------

df = pd.read_csv(TEST_PATH)

texts = (
    df["text"]
    .fillna("")
    .astype(str)
    .tolist()
)

true_labels = (
    df["label_text"]
    .astype(str)
    .tolist()
)

candidate_labels = list(
    LABEL_MAPPING.values()
)

reverse_mapping = {
    natural_label: class_label
    for class_label, natural_label
    in LABEL_MAPPING.items()
}


print("=" * 80)
print("FINAL BART-LARGE-MNLI BENCHMARK")
print("=" * 80)

print()
print(f"Test documents : {len(df)}")
print(f"Batch size     : {BATCH_SIZE}")
print()

print("Frozen configuration:")
print(
    f"Hypothesis template: "
    f"{HYPOTHESIS_TEMPLATE}"
)

for class_label, natural_label in LABEL_MAPPING.items():
    print(
        f"{class_label:<20} -> "
        f"{natural_label}"
    )

print()


# ---------------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------------

print("=" * 80)
print("LOADING MODEL")
print("=" * 80)

load_start = time.perf_counter()

classifier = pipeline(
    "zero-shot-classification",
    model=MODEL_NAME,
    device=-1,
)

load_time = (
    time.perf_counter()
    - load_start
)

print(
    f"Model load time: "
    f"{load_time:.2f} s"
)

print()


# ---------------------------------------------------------------------
# FINAL TEST
# ---------------------------------------------------------------------

print("=" * 80)
print("FINAL TEST")
print("=" * 80)

print()
print("Running inference...")

inference_start = time.perf_counter()

outputs = classifier(
    texts,
    candidate_labels=candidate_labels,
    hypothesis_template=HYPOTHESIS_TEMPLATE,
    multi_label=False,
    batch_size=BATCH_SIZE,
)

inference_time = (
    time.perf_counter()
    - inference_start
)


predictions = []
top_scores = []

for output in outputs:

    predicted_nli_label = (
        output["labels"][0]
    )

    prediction = (
        reverse_mapping[
            predicted_nli_label
        ]
    )

    predictions.append(
        prediction
    )

    top_scores.append(
        output["scores"][0]
    )


# ---------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------

accuracy = accuracy_score(
    true_labels,
    predictions,
)

macro_f1 = f1_score(
    true_labels,
    predictions,
    average="macro",
)

micro_f1 = f1_score(
    true_labels,
    predictions,
    average="micro",
)

balanced_accuracy = balanced_accuracy_score(
    true_labels,
    predictions,
)


class_names = [
    "complaint",
    "job_posting",
    "news",
    "policy_or_terms",
    "product_description",
]


report = classification_report(
    true_labels,
    predictions,
    labels=class_names,
    target_names=class_names,
    digits=4,
)


print()
print(f"Accuracy          : {accuracy:.4f}")
print(f"Macro-F1          : {macro_f1:.4f}")
print(f"Micro-F1          : {micro_f1:.4f}")
print(
    f"Balanced accuracy : "
    f"{balanced_accuracy:.4f}"
)

print()
print("Classification report:")
print()
print(report)


# ---------------------------------------------------------------------
# EFFICIENCY
# ---------------------------------------------------------------------

mean_time = (
    inference_time
    / len(df)
)

throughput = (
    len(df)
    / inference_time
)

print("=" * 80)
print("EFFICIENCY")
print("=" * 80)

print(
    f"Model load time     : "
    f"{load_time:.4f} s"
)

print(
    f"Inference time      : "
    f"{inference_time:.4f} s"
)

print(
    f"Average time/doc    : "
    f"{mean_time:.4f} s"
)

print(
    f"Documents/second    : "
    f"{throughput:.4f}"
)


# ---------------------------------------------------------------------
# SAVE PREDICTIONS
# ---------------------------------------------------------------------

PREDICTIONS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

predictions_df = df.copy()

predictions_df[
    "prediction_text"
] = predictions

predictions_df[
    "bart_score"
] = top_scores

predictions_df[
    "correct"
] = (
    predictions_df["label_text"]
    == predictions_df["prediction_text"]
)

predictions_df[
    "model_name"
] = MODEL_NAME

predictions_df[
    "evaluation_regime"
] = "zero-shot NLI"

predictions_df[
    "config_id"
] = "short_business_document"


predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------------------

cm = confusion_matrix(
    true_labels,
    predictions,
    labels=class_names,
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names,
)

CONFUSION_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

cm_df.to_csv(
    CONFUSION_PATH
)


# ---------------------------------------------------------------------
# PER-SOURCE RESULTS
# ---------------------------------------------------------------------

per_source_rows = []

for source, group in predictions_df.groupby(
    "source_dataset"
):

    source_accuracy = (
        group["correct"].mean()
    )

    source_macro_f1 = f1_score(
        group["label_text"],
        group["prediction_text"],
        average="macro",
        zero_division=0,
    )

    per_source_rows.append(
        {
            "source_dataset": source,
            "documents": len(group),
            "accuracy": source_accuracy,
            "macro_f1": source_macro_f1,
        }
    )


per_source_df = pd.DataFrame(
    per_source_rows
).sort_values(
    "source_dataset"
)

per_source_df.to_csv(
    PER_SOURCE_PATH,
    index=False,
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


# ---------------------------------------------------------------------
# SAVE SUMMARY
# ---------------------------------------------------------------------

summary = f"""
FINAL BART-LARGE-MNLI BENCHMARK

Model:
{MODEL_NAME}

Evaluation regime:
zero-shot NLI

Test documents:
{len(df)}

Selected configuration:
short_business_document

Hypothesis template:
{HYPOTHESIS_TEMPLATE}

Candidate labels:

complaint:
{LABEL_MAPPING["complaint"]}

job_posting:
{LABEL_MAPPING["job_posting"]}

news:
{LABEL_MAPPING["news"]}

policy_or_terms:
{LABEL_MAPPING["policy_or_terms"]}

product_description:
{LABEL_MAPPING["product_description"]}

Batch size:
{BATCH_SIZE}

FINAL TEST

Accuracy:
{accuracy:.6f}

Macro-F1:
{macro_f1:.6f}

Micro-F1:
{micro_f1:.6f}

Balanced accuracy:
{balanced_accuracy:.6f}

EFFICIENCY

Model load time:
{load_time:.6f} s

Inference time:
{inference_time:.6f} s

Average time/document:
{mean_time:.6f} s

Documents/second:
{throughput:.6f}

CLASSIFICATION REPORT

{report}

PER-SOURCE RESULTS

{per_source_df.to_string(index=False)}
""".strip()


SUMMARY_PATH.write_text(
    summary,
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# FINAL OUTPUT
# ---------------------------------------------------------------------

print()
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(PREDICTIONS_PATH)
print(CONFUSION_PATH)
print(PER_SOURCE_PATH)
print(SUMMARY_PATH)

print()
print(
    "FINAL BART-LARGE-MNLI BENCHMARK COMPLETED."
)