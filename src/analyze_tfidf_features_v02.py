from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42

DATASET_PATH = Path(
    "data/processed/composite_business_docs_v0_2.csv"
)

OUTPUT_PATH = Path(
    "results/tfidf_top_features_v0_2.csv"
)

TOP_N = 30


def main():
    print(f"Loading dataset from: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    X = df["text"]
    y = df["label_text"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = Pipeline(
        [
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

    print("Training model...")
    model.fit(X_train, y_train)

    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = np.array(
        tfidf.get_feature_names_out()
    )

    rows = []

    print("\nTOP FEATURES BY CLASS")
    print("=" * 80)

    for class_index, class_name in enumerate(
        classifier.classes_
    ):
        coefficients = classifier.coef_[class_index]

        top_indices = np.argsort(
            coefficients
        )[-TOP_N:][::-1]

        print(f"\nCLASS: {class_name}")
        print("-" * 80)

        for rank, index in enumerate(
            top_indices, start=1
        ):
            feature = feature_names[index]
            coefficient = coefficients[index]

            print(
                f"{rank:2d}. "
                f"{feature:<30} "
                f"{coefficient:.4f}"
            )

            rows.append(
                {
                    "class": class_name,
                    "rank": rank,
                    "feature": feature,
                    "coefficient": coefficient,
                }
            )

    results_df = pd.DataFrame(rows)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 80)
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()