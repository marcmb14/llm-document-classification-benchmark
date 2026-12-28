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
from sklearn.pipeline import Pipeline


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_STATE = 42

DATASET_PATH = (
    "data/processed/"
    "composite_business_docs_v0_3.csv"
)

OUTPUT_DIR = (
    "results/predictions"
)


# =============================================================================
# SOURCE DEFINITIONS
# =============================================================================

SOURCE_A = {

    "complaint":
        "WillisBack/dataset-financial-user-claim",

    "job_posting":
        "jacob-hugging-face/job-descriptions",

    "news":
        "KrossKinetic/"
        "SP500-Financial-News-Articles-Time-Series",

    "policy_or_terms":
        "joelniklaus/online_terms_of_service",

    "product_description":
        "Shopify/product-catalogue",
}


SOURCE_B = {

    "complaint":
        "Yelp/yelp_review_full",

    "job_posting":
        "lang-uk/"
        "recruitment-dataset-job-descriptions-english",

    "news":
        "danidanou/Reuters_Financial_News",

    "policy_or_terms":
        "chenghao/tos_pp_dataset",

    "product_description":
        "tasksource/esci",
}


# =============================================================================
# MODEL
# =============================================================================

def create_model():

    return Pipeline(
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


# =============================================================================
# BUILD SPLIT
# =============================================================================

def build_cross_source_split(
    df,
    train_sources,
    test_sources,
):

    train_parts = []
    test_parts = []

    for label_text in SOURCE_A:

        train_source = (
            train_sources[
                label_text
            ]
        )

        test_source = (
            test_sources[
                label_text
            ]
        )

        train_part = df[
            (
                df["label_text"]
                == label_text
            )
            &
            (
                df["source_dataset"]
                == train_source
            )
        ]

        test_part = df[
            (
                df["label_text"]
                == label_text
            )
            &
            (
                df["source_dataset"]
                == test_source
            )
        ]

        if len(train_part) != 200:
            raise RuntimeError(
                f"{label_text}: "
                f"expected 200 train rows "
                f"from {train_source}, "
                f"found {len(train_part)}."
            )

        if len(test_part) != 200:
            raise RuntimeError(
                f"{label_text}: "
                f"expected 200 test rows "
                f"from {test_source}, "
                f"found {len(test_part)}."
            )

        train_parts.append(
            train_part
        )

        test_parts.append(
            test_part
        )

    train_df = pd.concat(
        train_parts,
        ignore_index=True,
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True,
    )

    train_df = (
        train_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    test_df = (
        test_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    return (
        train_df,
        test_df,
    )


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_direction(
    df,
    train_sources,
    test_sources,
    direction_name,
):

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"CROSS-SOURCE: "
        f"{direction_name}"
    )

    print(
        "=" * 80
    )

    (
        train_df,
        test_df,
    ) = build_cross_source_split(
        df,
        train_sources,
        test_sources,
    )

    print(
        f"\nTrain documents: "
        f"{len(train_df)}"
    )

    print(
        f"Test documents:  "
        f"{len(test_df)}"
    )

    print(
        "\nTRAIN SOURCES:"
    )

    for (
        label_text,
        source,
    ) in train_sources.items():

        print(
            f"{label_text:22s} "
            f"{source}"
        )

    print(
        "\nTEST SOURCES:"
    )

    for (
        label_text,
        source,
    ) in test_sources.items():

        print(
            f"{label_text:22s} "
            f"{source}"
        )

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------

    X_train = (
        train_df["text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    X_test = (
        test_df["text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    y_train = (
        train_df["label"]
        .astype(int)
        .to_numpy()
    )

    y_test = (
        test_df["label"]
        .astype(int)
        .to_numpy()
    )

    # -------------------------------------------------------------------------
    # Train
    # -------------------------------------------------------------------------

    model = create_model()

    print(
        "\nTraining..."
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Predicting unseen sources..."
    )

    predictions = model.predict(
        X_test
    )

    # -------------------------------------------------------------------------
    # Labels
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
    )

    micro_f1 = f1_score(
        y_test,
        predictions,
        average="micro",
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            predictions,
        )
    )

    print(
        "\n"
        + "-" * 80
    )

    print(
        "RESULTS"
    )

    print(
        "-" * 80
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
            y_test,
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
        y_test,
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
    # Per-source accuracy
    # -------------------------------------------------------------------------

    result_df = (
        test_df[
            [
                "label",
                "label_text",
                "source_dataset",
                "text_length_words",
                "length_bucket",
            ]
        ]
        .copy()
    )

    result_df[
        "prediction"
    ] = predictions

    label_mapping = dict(
        zip(
            labels,
            class_names,
        )
    )

    result_df[
        "prediction_text"
    ] = (
        result_df[
            "prediction"
        ]
        .map(
            label_mapping
        )
    )

    result_df[
        "correct"
    ] = (
        result_df["label"]
        == result_df["prediction"]
    )

    print(
        "\nAccuracy by test source:"
    )

    print(
        result_df
        .groupby(
            [
                "label_text",
                "source_dataset",
            ]
        )[
            "correct"
        ]
        .mean()
    )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    safe_direction = (
        direction_name
        .lower()
        .replace(" ", "_")
        .replace("→", "to")
    )

    prediction_path = (
        f"{OUTPUT_DIR}/"
        f"cross_source_v03_"
        f"{safe_direction}_predictions.csv"
    )

    confusion_path = (
        f"{OUTPUT_DIR}/"
        f"cross_source_v03_"
        f"{safe_direction}_confusion.csv"
    )

    result_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8",
    )

    confusion_df.to_csv(
        confusion_path,
        encoding="utf-8",
    )

    print(
        f"\nPredictions saved to:\n"
        f"{prediction_path}"
    )

    return {
        "direction": direction_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "balanced_accuracy": (
            balanced_accuracy
        ),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():

    print(
        "=" * 80
    )

    print(
        "CROSS-SOURCE GENERALIZATION "
        "- DATASET V0.3"
    )

    print(
        "=" * 80
    )

    df = pd.read_csv(
        DATASET_PATH
    )

    print(
        f"\nTotal documents: "
        f"{len(df)}"
    )

    result_a_to_b = (
        evaluate_direction(
            df=df,
            train_sources=SOURCE_A,
            test_sources=SOURCE_B,
            direction_name="A_TO_B",
        )
    )

    result_b_to_a = (
        evaluate_direction(
            df=df,
            train_sources=SOURCE_B,
            test_sources=SOURCE_A,
            direction_name="B_TO_A",
        )
    )

    # -------------------------------------------------------------------------
    # Final comparison
    # -------------------------------------------------------------------------

    results = pd.DataFrame(
        [
            result_a_to_b,
            result_b_to_a,
        ]
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FINAL CROSS-SOURCE COMPARISON"
    )

    print(
        "=" * 80
    )

    print(
        results.to_string(
            index=False
        )
    )

    print(
        "\nMean Macro-F1: "
        f"{results['macro_f1'].mean():.4f}"
    )


if __name__ == "__main__":
    main()