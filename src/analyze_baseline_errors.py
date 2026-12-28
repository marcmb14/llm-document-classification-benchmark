from pathlib import Path

import pandas as pd


PREDICTIONS_PATH = Path("results/predictions/baseline_tfidf_logreg_predictions.csv")
REPORT_PATH = Path("results/baseline_tfidf_logreg_classification_report.txt")
CONFUSION_MATRIX_PATH = Path("results/baseline_tfidf_logreg_confusion_matrix.csv")


def print_separator(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH)

    print_separator("CLASSIFICATION REPORT")
    print(REPORT_PATH.read_text(encoding="utf-8"))

    print_separator("CONFUSION MATRIX")
    confusion_matrix = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)
    print(confusion_matrix)

    print_separator("ERROR SUMMARY")
    errors = predictions[predictions["true_label"] != predictions["predicted_label"]]

    print(f"Total predictions: {len(predictions)}")
    print(f"Total errors: {len(errors)}")

    if len(errors) == 0:
        print("No errors found.")
        return

    print("\nErrors by true label:")
    print(errors["true_label"].value_counts())

    print("\nErrors by predicted label:")
    print(errors["predicted_label"].value_counts())

    print("\nError pairs:")
    print(
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    print_separator("ERROR EXAMPLES")

    for i, (_, row) in enumerate(errors.iterrows()):
        print("\n" + "-" * 80)
        print(f"Error {i}")
        print(f"True label: {row['true_label']}")
        print(f"Predicted label: {row['predicted_label']}")
        print(row["text"][:1500])


if __name__ == "__main__":
    main()