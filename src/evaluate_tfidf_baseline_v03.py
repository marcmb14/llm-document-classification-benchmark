import os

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
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3.csv"
)

PREDICTIONS_PATH = (
    "results/predictions/"
    "tfidf_logreg_v03_predictions.csv"
)

CONFUSION_PATH = (
    "results/"
    "tfidf_logreg_v03_confusion_matrix.csv"
)


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("TF-IDF + LOGISTIC REGRESSION - DATASET V0.3")
    print("=" * 80)

    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        f"\nDocuments: {len(df)}"
    )

    print(
        "\nClass distribution:"
    )

    print(
        df["label_text"]
        .value_counts()
    )

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------

    X = (
        df["text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    y = (
        df["label"]
        .astype(int)
        .to_numpy()
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print(
        "\nRunning stratified 5-fold "
        "cross-validation..."
    )

    predictions = (
        cross_val_predict(
            model,
            X,
            y,
            cv=cv,
        )
    )

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    accuracy = accuracy_score(
        y,
        predictions,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
    )

    micro_f1 = f1_score(
        y,
        predictions,
        average="micro",
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y,
            predictions,
        )
    )

    labels_df = (
        df[
            [
                "label",
                "label_text",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            "label"
        )
    )

    labels = (
        labels_df[
            "label"
        ]
        .tolist()
    )

    class_names = (
        labels_df[
            "label_text"
        ]
        .tolist()
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "RESULTS"
    )

    print(
        "=" * 80
    )

    print(
        f"\nAccuracy:          "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro-F1:          "
        f"{macro_f1:.4f}"
    )

    print(
        f"Micro-F1:          "
        f"{micro_f1:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy:.4f}"
    )

    print(
        "\nClassification report:"
    )

    print(
        classification_report(
            y,
            predictions,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    # -------------------------------------------------------------------------
    # Confusion matrix
    # -------------------------------------------------------------------------

    matrix = confusion_matrix(
        y,
        predictions,
        labels=labels,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=[
            f"true_{name}"
            for name in class_names
        ],
        columns=[
            f"pred_{name}"
            for name in class_names
        ],
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        confusion_df
    )

    # -------------------------------------------------------------------------
    # Save predictions
    # -------------------------------------------------------------------------

    os.makedirs(
        "results/predictions",
        exist_ok=True,
    )

    output_df = df[
        [
            "label",
            "label_text",
            "source_dataset",
            "text_length_words",
            "length_bucket",
        ]
    ].copy()

    output_df[
        "prediction"
    ] = predictions

    label_mapping = dict(
        zip(
            labels,
            class_names,
        )
    )

    output_df[
        "prediction_text"
    ] = (
        output_df[
            "prediction"
        ]
        .map(
            label_mapping
        )
    )

    output_df[
        "correct"
    ] = (
        output_df["label"]
        == output_df["prediction"]
    )

    output_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
        encoding="utf-8",
    )

    confusion_df.to_csv(
        CONFUSION_PATH,
        encoding="utf-8",
    )

    print(
        "\nPredictions saved to:"
    )

    print(
        PREDICTIONS_PATH
    )

    print(
        "\nConfusion matrix saved to:"
    )

    print(
        CONFUSION_PATH
    )


if __name__ == "__main__":
    main()