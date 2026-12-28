from pathlib import Path
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42

DATASET_PATH = Path("data/processed/composite_business_docs_v0_2.csv")

RESULTS_DIR = Path("results")
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

RESULTS_PATH = RESULTS_DIR / "baseline_tfidf_logreg_v0_2_results.csv"

PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "baseline_tfidf_logreg_v0_2_predictions.csv"
)

REPORT_PATH = (
    RESULTS_DIR / "baseline_tfidf_logreg_v0_2_classification_report.txt"
)

CONFUSION_MATRIX_PATH = (
    RESULTS_DIR / "baseline_tfidf_logreg_v0_2_confusion_matrix.csv"
)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)

    X = df["text"]
    y = df["label_text"]

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTrain/test split:")
    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    print("\nTraining baseline model...")
    start_time = time.perf_counter()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    total_time = time.perf_counter() - start_time
    avg_time_per_sample = total_time / len(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print("\nBaseline results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")
    print(f"Total time: {total_time:.4f} seconds")
    print(f"Avg time per test sample: {avg_time_per_sample:.6f} seconds")

    results = pd.DataFrame(
        [
            {
                "model_name": "tfidf_logistic_regression",
                "model_family": "classical_ml",
                "dataset": DATASET_PATH.name,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "total_time_seconds": total_time,
                "avg_time_per_sample_seconds": avg_time_per_sample,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "random_state": RANDOM_STATE,
            }
        ]
    )

    results.to_csv(RESULTS_PATH, index=False)

    predictions = pd.DataFrame(
        {
            "text": X_test.reset_index(drop=True),
            "true_label": y_test.reset_index(drop=True),
            "predicted_label": pd.Series(y_pred),
        }
    )

    predictions.to_csv(PREDICTIONS_PATH, index=False)

    report = classification_report(y_test, y_pred)
    REPORT_PATH.write_text(report, encoding="utf-8")

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(CONFUSION_MATRIX_PATH, index=True)

    print("\nFiles saved:")
    print(f"- {RESULTS_PATH}")
    print(f"- {PREDICTIONS_PATH}")
    print(f"- {REPORT_PATH}")
    print(f"- {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()