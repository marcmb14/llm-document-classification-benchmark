import json
import time
import urllib.request
from pathlib import Path

import pandas as pd


VALIDATION_PATH = "data/processed/composite_business_docs_v0_3_validation.csv"
SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"

OUTPUT_PATH = Path(
    "results/predictions/ministral3_3b_viability_10_samples.csv"
)

VALID_LABELS = {
    "complaint",
    "job_posting",
    "news",
    "policy_or_terms",
    "product_description",
}


SYSTEM_PROMPT = """
You are a document classification system.

Classify each business document into exactly one of these categories:

- complaint: a customer complaint or grievance about a product, service, company, or financial issue.
- job_posting: a job advertisement or description of an employment position.
- news: a journalistic news article about companies, markets, economics, or business events.
- policy_or_terms: terms of service, privacy policy, legal conditions, or similar policy text.
- product_description: a commercial description of a product and its characteristics.

Return only the class label.

Valid labels:
complaint
job_posting
news
policy_or_terms
product_description
""".strip()


def classify(text):
    payload = {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": text,
            },
        ],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 20,
    }

    request = urllib.request.Request(
        SERVER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    elapsed = time.perf_counter() - start

    raw_output = result["choices"][0]["message"]["content"].strip()

    prediction = (
        raw_output
        .lower()
        .strip()
        .rstrip(".")
    )

    return prediction, raw_output, elapsed


df = pd.read_csv(VALIDATION_PATH)

# Una mostra de cadascuna de les 10 fonts.
samples = (
    df.groupby("source_dataset", group_keys=False)
    .head(1)
    .reset_index(drop=True)
)

assert len(samples) == 10

results = []

print("=" * 80)
print("MINISTRAL-3-3B VIABILITY TEST — 10 SOURCES")
print("=" * 80)

for i, row in samples.iterrows():
    prediction, raw_output, elapsed = classify(row["text"])

    valid_output = prediction in VALID_LABELS
    correct = valid_output and prediction == row["label_text"]

    results.append(
        {
            "source_dataset": row["source_dataset"],
            "true_label": row["label_text"],
            "prediction": prediction,
            "raw_output": raw_output,
            "valid_output": valid_output,
            "correct": correct,
            "time_seconds": elapsed,
            "text_length_words": row["text_length_words"],
        }
    )

    print()
    print(f"[{i + 1}/10]")
    print(f"Source     : {row['source_dataset']}")
    print(f"True label : {row['label_text']}")
    print(f"Prediction : {prediction}")
    print(f"Correct    : {correct}")
    print(f"Time       : {elapsed:.2f} s")


results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)


print()
print("=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Samples              : {len(results_df)}")
print(f"Correct              : {results_df['correct'].sum()}")
print(f"Accuracy (diagnostic): {results_df['correct'].mean():.4f}")
print(f"Invalid outputs      : {(~results_df['valid_output']).sum()}")

print()
print(
    f"Mean time/document   : "
    f"{results_df['time_seconds'].mean():.2f} s"
)

print(
    f"Median time/document : "
    f"{results_df['time_seconds'].median():.2f} s"
)

print(
    f"Min time/document    : "
    f"{results_df['time_seconds'].min():.2f} s"
)

print(
    f"Max time/document    : "
    f"{results_df['time_seconds'].max():.2f} s"
)

estimated_300 = (
    results_df["time_seconds"].mean() * 300 / 60
)

print(
    f"Estimated 300 docs   : "
    f"{estimated_300:.1f} min"
)

print()
print(f"Saved: {OUTPUT_PATH}")