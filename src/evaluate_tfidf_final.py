import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


RANDOM_STATE = 42

TRAIN_PATH = "data/processed/composite_business_docs_v0_3_train.csv"
VALIDATION_PATH = "data/processed/composite_business_docs_v0_3_validation.csv"
TEST_PATH = "data/processed/composite_business_docs_v0_3_test.csv"

PREDICTIONS_PATH = Path(
    "results/predictions/tfidf_logreg_final_test_predictions.csv"
)

CONFUSION_PATH = Path(
    "results/tfidf_logreg_final_confusion_matrix.csv"
)

SUMMARY_PATH = Path(
    "results/tfidf_logreg_final_summary.txt"
)


# Candidats seleccionats exclusivament amb validation.
C_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def load_split(path):
    df = pd.read_csv(path)

    X = (
        df["text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    y = df["label"].astype(int).to_numpy()

    return df, X, y


def build_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=50_000,
    )


print("=" * 80)
print("FINAL TF-IDF + LOGISTIC REGRESSION BENCHMARK")
print("=" * 80)
print()

train_df, X_train, y_train = load_split(TRAIN_PATH)
val_df, X_val, y_val = load_split(VALIDATION_PATH)
test_df, X_test, y_test = load_split(TEST_PATH)

print(f"Train documents      : {len(train_df)}")
print(f"Validation documents : {len(val_df)}")
print(f"Test documents       : {len(test_df)}")
print()


# ---------------------------------------------------------------------
# 1. HYPERPARAMETER SELECTION ON VALIDATION
# ---------------------------------------------------------------------

print("=" * 80)
print("HYPERPARAMETER SELECTION — VALIDATION")
print("=" * 80)
print()

vectorizer = build_vectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

validation_results = []

for c in C_VALUES:

    model = LogisticRegression(
        C=c,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    model.fit(
        X_train_tfidf,
        y_train,
    )

    predictions = model.predict(
        X_val_tfidf
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
    )

    accuracy = accuracy_score(
        y_val,
        predictions,
    )

    validation_results.append(
        {
            "C": c,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
        }
    )

    print(
        f"C={c:<5} "
        f"Macro-F1={macro_f1:.4f} "
        f"Accuracy={accuracy:.4f}"
    )


validation_results_df = pd.DataFrame(
    validation_results
)

best_row = (
    validation_results_df
    .sort_values(
        by=["macro_f1", "accuracy", "C"],
        ascending=[False, False, True],
    )
    .iloc[0]
)

best_c = float(best_row["C"])

print()
print(f"Selected C: {best_c}")
print()


# ---------------------------------------------------------------------
# 2. FINAL TRAINING
# ---------------------------------------------------------------------

print("=" * 80)
print("FINAL TRAINING — TRAIN + VALIDATION")
print("=" * 80)
print()

train_val_df = pd.concat(
    [train_df, val_df],
    ignore_index=True,
)

X_train_val = (
    train_val_df["text"]
    .fillna("")
    .astype(str)
    .tolist()
)

y_train_val = (
    train_val_df["label"]
    .astype(int)
    .to_numpy()
)

final_vectorizer = build_vectorizer()

train_start = time.perf_counter()

X_train_val_tfidf = (
    final_vectorizer.fit_transform(
        X_train_val
    )
)

final_model = LogisticRegression(
    C=best_c,
    max_iter=2000,
    random_state=RANDOM_STATE,
)

final_model.fit(
    X_train_val_tfidf,
    y_train_val,
)

training_time = (
    time.perf_counter()
    - train_start
)


# ---------------------------------------------------------------------
# 3. FINAL TEST
# ---------------------------------------------------------------------

print("=" * 80)
print("FINAL TEST")
print("=" * 80)
print()

inference_start = time.perf_counter()

# End-to-end inference:
# raw text -> TF-IDF representation -> prediction
X_test_tfidf = final_vectorizer.transform(
    X_test
)

test_predictions = final_model.predict(
    X_test_tfidf
)

inference_time = (
    time.perf_counter()
    - inference_start
)

accuracy = accuracy_score(
    y_test,
    test_predictions,
)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
)

micro_f1 = f1_score(
    y_test,
    test_predictions,
    average="micro",
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    test_predictions,
)

label_mapping = (
    train_val_df[
        ["label", "label_text"]
    ]
    .drop_duplicates()
    .sort_values("label")
)

labels = label_mapping["label"].tolist()
class_names = label_mapping["label_text"].tolist()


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

report = classification_report(
    y_test,
    test_predictions,
    labels=labels,
    target_names=class_names,
    digits=4,
)

print(report)


# ---------------------------------------------------------------------
# 4. EFFICIENCY
# ---------------------------------------------------------------------

average_time = (
    inference_time
    / len(test_df)
)

throughput = (
    len(test_df)
    / inference_time
)

print("=" * 80)
print("EFFICIENCY")
print("=" * 80)

print(
    f"Training time       : "
    f"{training_time:.4f} s"
)

print(
    f"Inference time      : "
    f"{inference_time:.4f} s"
)

print(
    f"Average time/doc    : "
    f"{average_time:.6f} s"
)

print(
    f"Documents/second    : "
    f"{throughput:.2f}"
)


# ---------------------------------------------------------------------
# 5. SAVE PREDICTIONS
# ---------------------------------------------------------------------

PREDICTIONS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

predictions_df = test_df.copy()

predictions_df["prediction"] = (
    test_predictions
)

label_to_text = dict(
    zip(
        label_mapping["label"],
        label_mapping["label_text"],
    )
)

predictions_df["prediction_text"] = (
    predictions_df["prediction"]
    .map(label_to_text)
)

predictions_df["correct"] = (
    predictions_df["label"]
    == predictions_df["prediction"]
)

predictions_df["model_name"] = (
    "TF-IDF + Logistic Regression"
)

predictions_df["evaluation_regime"] = (
    "supervised"
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# 6. CONFUSION MATRIX
# ---------------------------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels,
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
# 7. SAVE SUMMARY
# ---------------------------------------------------------------------

summary = f"""
FINAL TF-IDF + LOGISTIC REGRESSION

Dataset:
composite_business_docs_v0_3

Train:
{len(train_df)}

Validation:
{len(val_df)}

Test:
{len(test_df)}

Selected C:
{best_c}

Validation candidates:
{validation_results_df.to_string(index=False)}

FINAL TEST

Accuracy:
{accuracy:.6f}

Macro-F1:
{macro_f1:.6f}

Micro-F1:
{micro_f1:.6f}

Balanced accuracy:
{balanced_accuracy:.6f}

Training time:
{training_time:.6f} s

Inference time:
{inference_time:.6f} s

Average time/document:
{average_time:.8f} s

Documents/second:
{throughput:.4f}

CLASSIFICATION REPORT

{report}
""".strip()

SUMMARY_PATH.write_text(
    summary,
    encoding="utf-8",
)


print()
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(PREDICTIONS_PATH)
print(CONFUSION_PATH)
print(SUMMARY_PATH)

print()
print(
    "FINAL TF-IDF BENCHMARK COMPLETED."
)