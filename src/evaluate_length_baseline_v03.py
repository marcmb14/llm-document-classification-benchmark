import os

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3.csv"
)

OUTPUT_PATH = (
    "results/predictions/"
    "length_baseline_v03_predictions.csv"
)


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("LENGTH-ONLY BASELINE - DATASET V0.3")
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
    # Feature
    # -------------------------------------------------------------------------

    X = (
        df[
            ["text_length_words"]
        ]
        .values
    )

    y = (
        df[
            "label"
        ]
        .values
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------

    model = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=(
                        RANDOM_STATE
                    ),
                ),
            ),
        ]
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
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

    labels = (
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

    print(
        classification_report(
            y,
            predictions,
            labels=labels[
                "label"
            ].tolist(),
            target_names=labels[
                "label_text"
            ].tolist(),
            digits=4,
            zero_division=0,
        )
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
            labels["label"],
            labels["label_text"],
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

    output_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )

    print(
        f"\nPredictions saved to:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()