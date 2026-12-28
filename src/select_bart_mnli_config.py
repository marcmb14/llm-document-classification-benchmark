import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from transformers import pipeline


MODEL_NAME = "facebook/bart-large-mnli"

VALIDATION_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_validation.csv"
)

RESULTS_PATH = Path(
    "results/"
    "bart_mnli_validation_config_results.csv"
)

SELECTED_CONFIG_PATH = Path(
    "results/"
    "bart_mnli_selected_config.txt"
)

PREDICTIONS_DIR = Path(
    "results/predictions"
)

BATCH_SIZE = 8


# ---------------------------------------------------------------------
# CONFIGURATIONS
# ---------------------------------------------------------------------

SHORT_LABELS = {
    "complaint": "a customer complaint",
    "job_posting": "a job posting",
    "news": "a business news article",
    "policy_or_terms": "a policy or terms of service document",
    "product_description": "a product description",
}


DESCRIPTIVE_LABELS = {
    "complaint": (
        "a customer complaint or grievance about a product, "
        "service, company, or financial issue"
    ),
    "job_posting": (
        "a job advertisement describing an employment position"
    ),
    "news": (
        "a journalistic business or financial news article"
    ),
    "policy_or_terms": (
        "a legal policy, privacy policy, or terms of service document"
    ),
    "product_description": (
        "a commercial description of a product and its characteristics"
    ),
}


CONFIGS = [
    {
        "config_id": "short_document",
        "labels": SHORT_LABELS,
        "template": "This document is {}.",
    },
    {
        "config_id": "short_business_document",
        "labels": SHORT_LABELS,
        "template": "This business document is {}.",
    },
    {
        "config_id": "descriptive_document",
        "labels": DESCRIPTIVE_LABELS,
        "template": "This document is {}.",
    },
    {
        "config_id": "descriptive_business_document",
        "labels": DESCRIPTIVE_LABELS,
        "template": "This business document is {}.",
    },
]


# ---------------------------------------------------------------------
# LOAD VALIDATION
# ---------------------------------------------------------------------

df = pd.read_csv(VALIDATION_PATH)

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


print("=" * 80)
print("BART-LARGE-MNLI — VALIDATION CONFIGURATION SELECTION")
print("=" * 80)

print()
print(f"Validation documents : {len(df)}")
print(f"Configurations       : {len(CONFIGS)}")
print(f"Batch size           : {BATCH_SIZE}")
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
# EVALUATE CONFIGURATIONS
# ---------------------------------------------------------------------

all_results = []

PREDICTIONS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


for config_index, config in enumerate(CONFIGS, start=1):

    config_id = config["config_id"]
    label_mapping = config["labels"]
    template = config["template"]

    candidate_labels = list(
        label_mapping.values()
    )

    reverse_mapping = {
        natural_label: class_label
        for class_label, natural_label
        in label_mapping.items()
    }

    print("=" * 80)
    print(
        f"CONFIG {config_index}/{len(CONFIGS)}: "
        f"{config_id}"
    )
    print("=" * 80)

    print(f"Template: {template}")

    for class_label, natural_label in label_mapping.items():
        print(
            f"{class_label:<20} -> "
            f"{natural_label}"
        )

    print()
    print("Running validation...")

    start = time.perf_counter()

    outputs = classifier(
        texts,
        candidate_labels=candidate_labels,
        hypothesis_template=template,
        multi_label=False,
        batch_size=BATCH_SIZE,
    )

    elapsed = (
        time.perf_counter()
        - start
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

    mean_time = (
        elapsed
        / len(df)
    )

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
        f"Total time        : "
        f"{elapsed:.2f} s"
    )

    print(
        f"Mean time/doc     : "
        f"{mean_time:.4f} s"
    )

    print()


    # -------------------------------------------------------------
    # SAVE PREDICTIONS FOR THIS CONFIG
    # -------------------------------------------------------------

    predictions_df = df.copy()

    predictions_df[
        "prediction"
    ] = predictions

    predictions_df[
        "correct"
    ] = (
        predictions_df["label_text"]
        == predictions_df["prediction"]
    )

    predictions_df[
        "bart_score"
    ] = top_scores

    predictions_df[
        "config_id"
    ] = config_id

    prediction_path = (
        PREDICTIONS_DIR
        / f"bart_mnli_validation_{config_id}.csv"
    )

    predictions_df.to_csv(
        prediction_path,
        index=False,
    )


    all_results.append(
        {
            "config_id": config_id,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "micro_f1": micro_f1,
            "balanced_accuracy": balanced_accuracy,
            "total_time_seconds": elapsed,
            "mean_time_document_seconds": mean_time,
            "hypothesis_template": template,
            "complaint_label": (
                label_mapping["complaint"]
            ),
            "job_posting_label": (
                label_mapping["job_posting"]
            ),
            "news_label": (
                label_mapping["news"]
            ),
            "policy_or_terms_label": (
                label_mapping["policy_or_terms"]
            ),
            "product_description_label": (
                label_mapping["product_description"]
            ),
        }
    )


# ---------------------------------------------------------------------
# SELECT BEST CONFIGURATION
# ---------------------------------------------------------------------

results_df = pd.DataFrame(
    all_results
)

results_df = (
    results_df
    .sort_values(
        by=[
            "macro_f1",
            "accuracy",
            "config_id",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )
    .reset_index(drop=True)
)


best = results_df.iloc[0]


print("=" * 80)
print("VALIDATION RESULTS")
print("=" * 80)

print()

print(
    results_df[
        [
            "config_id",
            "macro_f1",
            "accuracy",
            "balanced_accuracy",
        ]
    ].to_string(
        index=False
    )
)

print()

print("=" * 80)
print("SELECTED CONFIGURATION")
print("=" * 80)

print()

print(
    f"Config ID : "
    f"{best['config_id']}"
)

print(
    f"Macro-F1  : "
    f"{best['macro_f1']:.4f}"
)

print(
    f"Accuracy  : "
    f"{best['accuracy']:.4f}"
)

print(
    f"Template  : "
    f"{best['hypothesis_template']}"
)


# ---------------------------------------------------------------------
# SAVE SUMMARY
# ---------------------------------------------------------------------

RESULTS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    RESULTS_PATH,
    index=False,
)


selected_text = f"""
BART-LARGE-MNLI SELECTED CONFIGURATION

Model:
{MODEL_NAME}

Selection split:
validation

Config ID:
{best['config_id']}

Macro-F1:
{best['macro_f1']:.6f}

Accuracy:
{best['accuracy']:.6f}

Hypothesis template:
{best['hypothesis_template']}

Candidate labels:

complaint:
{best['complaint_label']}

job_posting:
{best['job_posting_label']}

news:
{best['news_label']}

policy_or_terms:
{best['policy_or_terms_label']}

product_description:
{best['product_description_label']}

No test documents were used during configuration selection.
""".strip()


SELECTED_CONFIG_PATH.write_text(
    selected_text,
    encoding="utf-8",
)


print()
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(RESULTS_PATH)
print(SELECTED_CONFIG_PATH)

print()

for config in CONFIGS:

    print(
        PREDICTIONS_DIR
        / (
            "bart_mnli_validation_"
            f"{config['config_id']}.csv"
        )
    )