import time
from pathlib import Path

import pandas as pd
from transformers import pipeline


VALIDATION_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3_validation.csv"
)

OUTPUT_PATH = Path(
    "results/predictions/"
    "bart_large_mnli_viability_10_samples.csv"
)

MODEL_NAME = "facebook/bart-large-mnli"


# Etiquetes formulades com a conceptes naturals per a NLI.
CANDIDATE_LABELS = {
    "complaint": "customer complaint",
    "job_posting": "job posting",
    "news": "business news article",
    "policy_or_terms": "policy or terms of service",
    "product_description": "product description",
}

REVERSE_LABELS = {
    value: key
    for key, value in CANDIDATE_LABELS.items()
}


print("=" * 80)
print("LOADING BART-LARGE-MNLI")
print("=" * 80)

load_start = time.perf_counter()

classifier = pipeline(
    "zero-shot-classification",
    model=MODEL_NAME,
    device=-1,  # CPU
)

load_time = time.perf_counter() - load_start

print(f"Model load time: {load_time:.2f} s")
print()


df = pd.read_csv(VALIDATION_PATH)

# Exactament el mateix criteri que amb els LLM:
# una mostra de cadascuna de les 10 fonts.
samples = (
    df.groupby("source_dataset", group_keys=False)
    .head(1)
    .reset_index(drop=True)
)

assert len(samples) == 10


results = []

print("=" * 80)
print("BART-LARGE-MNLI VIABILITY TEST — 10 SOURCES")
print("=" * 80)

candidate_values = list(CANDIDATE_LABELS.values())

for i, row in samples.iterrows():

    start = time.perf_counter()

    output = classifier(
        row["text"],
        candidate_labels=candidate_values,
        hypothesis_template="This document is a {}.",
        multi_label=False,
    )

    elapsed = time.perf_counter() - start

    predicted_nli_label = output["labels"][0]
    prediction = REVERSE_LABELS[predicted_nli_label]

    correct = prediction == row["label_text"]

    results.append(
        {
            "source_dataset": row["source_dataset"],
            "true_label": row["label_text"],
            "prediction": prediction,
            "nli_label": predicted_nli_label,
            "score": output["scores"][0],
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
    print(f"Score      : {output['scores'][0]:.4f}")
    print(f"Correct    : {correct}")
    print(f"Time       : {elapsed:.2f} s")


results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


print()
print("=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Samples              : {len(results_df)}")
print(f"Correct              : {results_df['correct'].sum()}")

print(
    f"Accuracy (diagnostic): "
    f"{results_df['correct'].mean():.4f}"
)

print()
print(f"Model load time      : {load_time:.2f} s")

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
    results_df["time_seconds"].mean()
    * 300
    / 60
)

print(
    f"Estimated 300 docs   : "
    f"{estimated_300:.1f} min"
)

print()
print(f"Saved: {OUTPUT_PATH}")