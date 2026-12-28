from pathlib import Path

import pandas as pd


MODELS = {
    "Qwen3-4B": "qwen3_4b",
    "Phi-4-mini": "phi4_mini",
    "Gemma 3 4B": "gemma3_4b",
    "Ministral 3 3B": "ministral3_3b",
}

PRED_DIR = Path("results/predictions")
OUT_DIR = Path("results/error_analysis")


def clean_prediction(series):
    return (
        series.fillna("<INVALID>")
        .astype(str)
        .str.strip()
        .replace("", "<INVALID>")
    )


def print_patterns(title, df, n=10):
    print()
    print(title)

    if df.empty:
        print("(cap cas)")
    else:
        print(df.head(n).to_string(index=False))


def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    global_rows = []

    print("=" * 90)
    print("QUALITATIVE ERROR ANALYSIS — ZERO-SHOT vs 5-SHOT")
    print("=" * 90)

    for model_name, tag in MODELS.items():

        zero_path = (
            PRED_DIR
            / f"{tag}_zero_shot_final_test_predictions.csv"
        )

        five_path = (
            PRED_DIR
            / f"{tag}_5shot_final_test_predictions.csv"
        )

        zero = pd.read_csv(zero_path)
        five = pd.read_csv(five_path)

        # Comprovem que són exactament els mateixos documents.
        if len(zero) != len(five):
            raise ValueError(
                f"{model_name}: nombre de files diferent."
            )

        for col in [
            "text",
            "label_text",
            "source_dataset",
        ]:
            if not zero[col].astype(str).equals(
                five[col].astype(str)
            ):
                raise ValueError(
                    f"{model_name}: la columna {col} no coincideix."
                )

        df = pd.DataFrame(
            {
                "test_index": range(len(zero)),
                "text": zero["text"].astype(str),
                "label_text": zero["label_text"].astype(str),
                "source_dataset": zero[
                    "source_dataset"
                ].astype(str),

                "zero_prediction": clean_prediction(
                    zero["prediction_text"]
                ),

                "five_prediction": clean_prediction(
                    five["prediction_text"]
                ),
            }
        )

        df["zero_correct"] = (
            df["zero_prediction"]
            == df["label_text"]
        )

        df["five_correct"] = (
            df["five_prediction"]
            == df["label_text"]
        )

        df["transition"] = "both_wrong"

        df.loc[
            df["zero_correct"]
            & df["five_correct"],
            "transition",
        ] = "both_correct"

        df.loc[
            df["zero_correct"]
            & ~df["five_correct"],
            "transition",
        ] = "zero_correct_5wrong"

        df.loc[
            ~df["zero_correct"]
            & df["five_correct"],
            "transition",
        ] = "zero_wrong_5correct"

        transitions = (
            df["transition"]
            .value_counts()
            .reindex(
                [
                    "both_correct",
                    "zero_correct_5wrong",
                    "zero_wrong_5correct",
                    "both_wrong",
                ],
                fill_value=0,
            )
        )

        zero_errors = (
            df[~df["zero_correct"]]
            .groupby(
                [
                    "label_text",
                    "zero_prediction",
                ]
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        five_errors = (
            df[~df["five_correct"]]
            .groupby(
                [
                    "label_text",
                    "five_prediction",
                ]
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        degradations = (
            df[
                df["transition"]
                == "zero_correct_5wrong"
            ]
            .groupby(
                [
                    "label_text",
                    "five_prediction",
                    "source_dataset",
                ]
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        improvements = (
            df[
                df["transition"]
                == "zero_wrong_5correct"
            ]
            .groupby(
                [
                    "label_text",
                    "zero_prediction",
                    "source_dataset",
                ]
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        print()
        print("=" * 90)
        print(model_name)
        print("=" * 90)

        print(
            f"Zero-shot correctes : "
            f"{df['zero_correct'].sum()}/300"
        )

        print(
            f"5-shot correctes    : "
            f"{df['five_correct'].sum()}/300"
        )

        print()
        print("Transicions:")
        print(transitions.to_string())

        print_patterns(
            "Errors zero-shot més freqüents:",
            zero_errors,
        )

        print_patterns(
            "Errors 5-shot més freqüents:",
            five_errors,
        )

        print_patterns(
            "Degradacions "
            "(zero-shot correcte -> 5-shot incorrecte):",
            degradations,
        )

        print_patterns(
            "Millores "
            "(zero-shot incorrecte -> 5-shot correcte):",
            improvements,
        )

        # Guardem tots els documents per poder analitzar
        # exemples concrets després.
        df.to_csv(
            OUT_DIR
            / f"{tag}_paired_error_changes.csv",
            index=False,
        )

        global_rows.append(
            {
                "model": model_name,

                "both_correct": int(
                    transitions["both_correct"]
                ),

                "zero_correct_5wrong": int(
                    transitions["zero_correct_5wrong"]
                ),

                "zero_wrong_5correct": int(
                    transitions["zero_wrong_5correct"]
                ),

                "both_wrong": int(
                    transitions["both_wrong"]
                ),
            }
        )

    global_df = pd.DataFrame(
        global_rows
    )

    global_df.to_csv(
        OUT_DIR
        / "zero_vs_5shot_error_transition_summary.csv",
        index=False,
    )

    print()
    print("=" * 90)
    print("GLOBAL SUMMARY")
    print("=" * 90)

    print(
        global_df.to_string(
            index=False
        )
    )

    print()
    print(
        "Resultats guardats a:",
        OUT_DIR,
    )


if __name__ == "__main__":
    main()