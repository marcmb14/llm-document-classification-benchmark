from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


SEED = 42
N_BOOTSTRAP = 10_000
ALPHA = 0.05

VALID_LABELS = [
    "complaint",
    "job_posting",
    "news",
    "policy_or_terms",
    "product_description",
]

MODELS = {
    "Qwen3-4B": (
        "results/predictions/qwen3_4b_zero_shot_final_test_predictions.csv",
        "results/predictions/qwen3_4b_5shot_final_test_predictions.csv",
    ),
    "Phi-4-mini": (
        "results/predictions/phi4_mini_zero_shot_final_test_predictions.csv",
        "results/predictions/phi4_mini_5shot_final_test_predictions.csv",
    ),
    "Gemma 3 4B": (
        "results/predictions/gemma3_4b_zero_shot_final_test_predictions.csv",
        "results/predictions/gemma3_4b_5shot_final_test_predictions.csv",
    ),
    "Ministral 3 3B": (
        "results/predictions/ministral3_3b_zero_shot_final_test_predictions.csv",
        "results/predictions/ministral3_3b_5shot_final_test_predictions.csv",
    ),
}


def macro_f1(y_true, y_pred):
    return f1_score(
        y_true,
        y_pred,
        labels=VALID_LABELS,
        average="macro",
        zero_division=0,
    )


def percentile_ci(values):
    lower = np.percentile(values, 100 * ALPHA / 2)
    upper = np.percentile(values, 100 * (1 - ALPHA / 2))
    return float(lower), float(upper)


def check_alignment(zero_df, few_df, model_name):
    if len(zero_df) != len(few_df):
        raise ValueError(
            f"{model_name}: diferent nombre de files "
            f"({len(zero_df)} vs {len(few_df)})"
        )

    if not np.array_equal(
        zero_df["label_text"].astype(str).to_numpy(),
        few_df["label_text"].astype(str).to_numpy(),
    ):
        raise ValueError(
            f"{model_name}: els true_label no coincideixen."
        )

    if "text" in zero_df.columns and "text" in few_df.columns:
        if not np.array_equal(
            zero_df["text"].astype(str).to_numpy(),
            few_df["text"].astype(str).to_numpy(),
        ):
            raise ValueError(
                f"{model_name}: els documents no coincideixen."
            )


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.empty(m)
    running_max = 0.0

    for i, p in enumerate(sorted_p):
        adjusted = (m - i) * p
        running_max = max(running_max, adjusted)
        adjusted_sorted[i] = min(running_max, 1.0)

    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted

    return adjusted


def main():
    output_dir = Path("results/statistical")
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    results = []

    print("=" * 90)
    print("ZERO-SHOT vs 5-SHOT — STATISTICAL ANALYSIS")
    print("=" * 90)
    print(f"Bootstrap resamples : {N_BOOTSTRAP}")
    print(f"Bootstrap seed      : {SEED}")
    print(f"Confidence level    : {(1 - ALPHA) * 100:.0f}%")
    print()

    for model_name, (zero_path, few_path) in MODELS.items():

        print("=" * 90)
        print(model_name)
        print("=" * 90)

        zero_path = Path(zero_path)
        few_path = Path(few_path)

        if not zero_path.exists():
            raise FileNotFoundError(zero_path)

        if not few_path.exists():
            raise FileNotFoundError(few_path)

        zero_df = pd.read_csv(zero_path)
        few_df = pd.read_csv(few_path)

        required = {"label_text", "prediction_text"}

        if not required.issubset(zero_df.columns):
            raise ValueError(
                f"{zero_path} no conté les columnes necessàries."
            )

        if not required.issubset(few_df.columns):
            raise ValueError(
                f"{few_path} no conté les columnes necessàries."
            )

        check_alignment(zero_df, few_df, model_name)

        y_true = zero_df["label_text"].astype(str).to_numpy()
        pred_zero = zero_df["prediction_text"].astype(str).to_numpy()
        pred_few = few_df["prediction_text"].astype(str).to_numpy()

        n = len(y_true)

        acc_zero = accuracy_score(y_true, pred_zero)
        acc_few = accuracy_score(y_true, pred_few)

        f1_zero = macro_f1(y_true, pred_zero)
        f1_few = macro_f1(y_true, pred_few)

        correct_zero = pred_zero == y_true
        correct_few = pred_few == y_true

        # McNemar discordant pairs:
        # b = zero-shot correct, 5-shot wrong
        # c = zero-shot wrong, 5-shot correct
        b = int(np.sum(correct_zero & ~correct_few))
        c = int(np.sum(~correct_zero & correct_few))

        discordant = b + c

        if discordant == 0:
            mcnemar_p = 1.0
        else:
            mcnemar_p = binomtest(
                min(b, c),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue

        boot_acc_zero = np.empty(N_BOOTSTRAP)
        boot_acc_few = np.empty(N_BOOTSTRAP)
        boot_delta_acc = np.empty(N_BOOTSTRAP)

        boot_f1_zero = np.empty(N_BOOTSTRAP)
        boot_f1_few = np.empty(N_BOOTSTRAP)
        boot_delta_f1 = np.empty(N_BOOTSTRAP)

        for i in range(N_BOOTSTRAP):
            idx = rng.integers(
                0,
                n,
                size=n,
            )

            yt = y_true[idx]
            pz = pred_zero[idx]
            pf = pred_few[idx]

            az = accuracy_score(yt, pz)
            af = accuracy_score(yt, pf)

            fz = macro_f1(yt, pz)
            ff = macro_f1(yt, pf)

            boot_acc_zero[i] = az
            boot_acc_few[i] = af
            boot_delta_acc[i] = af - az

            boot_f1_zero[i] = fz
            boot_f1_few[i] = ff
            boot_delta_f1[i] = ff - fz

        acc_zero_ci = percentile_ci(boot_acc_zero)
        acc_few_ci = percentile_ci(boot_acc_few)
        delta_acc_ci = percentile_ci(boot_delta_acc)

        f1_zero_ci = percentile_ci(boot_f1_zero)
        f1_few_ci = percentile_ci(boot_f1_few)
        delta_f1_ci = percentile_ci(boot_delta_f1)

        result = {
            "model": model_name,

            "accuracy_zero": acc_zero,
            "accuracy_zero_ci_low": acc_zero_ci[0],
            "accuracy_zero_ci_high": acc_zero_ci[1],

            "accuracy_5shot": acc_few,
            "accuracy_5shot_ci_low": acc_few_ci[0],
            "accuracy_5shot_ci_high": acc_few_ci[1],

            "delta_accuracy": acc_few - acc_zero,
            "delta_accuracy_ci_low": delta_acc_ci[0],
            "delta_accuracy_ci_high": delta_acc_ci[1],

            "macro_f1_zero": f1_zero,
            "macro_f1_zero_ci_low": f1_zero_ci[0],
            "macro_f1_zero_ci_high": f1_zero_ci[1],

            "macro_f1_5shot": f1_few,
            "macro_f1_5shot_ci_low": f1_few_ci[0],
            "macro_f1_5shot_ci_high": f1_few_ci[1],

            "delta_macro_f1": f1_few - f1_zero,
            "delta_macro_f1_ci_low": delta_f1_ci[0],
            "delta_macro_f1_ci_high": delta_f1_ci[1],

            "zero_correct_few_wrong": b,
            "zero_wrong_few_correct": c,
            "discordant_pairs": discordant,

            "mcnemar_exact_p": mcnemar_p,
        }

        results.append(result)

        print(f"Documents              : {n}")
        print()
        print(
            f"Accuracy zero-shot     : {acc_zero:.4f} "
            f"[{acc_zero_ci[0]:.4f}, {acc_zero_ci[1]:.4f}]"
        )
        print(
            f"Accuracy 5-shot        : {acc_few:.4f} "
            f"[{acc_few_ci[0]:.4f}, {acc_few_ci[1]:.4f}]"
        )
        print(
            f"Delta accuracy         : {acc_few - acc_zero:+.4f} "
            f"[{delta_acc_ci[0]:+.4f}, {delta_acc_ci[1]:+.4f}]"
        )
        print()
        print(
            f"Macro-F1 zero-shot     : {f1_zero:.4f} "
            f"[{f1_zero_ci[0]:.4f}, {f1_zero_ci[1]:.4f}]"
        )
        print(
            f"Macro-F1 5-shot        : {f1_few:.4f} "
            f"[{f1_few_ci[0]:.4f}, {f1_few_ci[1]:.4f}]"
        )
        print(
            f"Delta Macro-F1         : {f1_few - f1_zero:+.4f} "
            f"[{delta_f1_ci[0]:+.4f}, {delta_f1_ci[1]:+.4f}]"
        )
        print()
        print(
            f"Zero correct / 5 wrong : {b}"
        )
        print(
            f"Zero wrong / 5 correct : {c}"
        )
        print(
            f"Discordant pairs       : {discordant}"
        )
        print(
            f"McNemar exact p        : {mcnemar_p:.8f}"
        )
        print()

    results_df = pd.DataFrame(results)

    results_df["mcnemar_holm_p"] = holm_adjust(
        results_df["mcnemar_exact_p"].to_numpy()
    )

    results_df["mcnemar_significant_0.05"] = (
        results_df["mcnemar_holm_p"] < 0.05
    )

    csv_path = (
        output_dir
        / "zero_vs_5shot_statistical_results.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False,
    )

    txt_path = (
        output_dir
        / "zero_vs_5shot_statistical_summary.txt"
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "ZERO-SHOT vs 5-SHOT — STATISTICAL ANALYSIS\n"
        )
        f.write("=" * 80 + "\n\n")
        f.write(
            f"Bootstrap resamples: {N_BOOTSTRAP}\n"
        )
        f.write(
            f"Bootstrap seed: {SEED}\n"
        )
        f.write(
            f"Confidence level: {(1 - ALPHA) * 100:.0f}%\n\n"
        )

        for _, row in results_df.iterrows():

            f.write(
                f"{row['model']}\n"
            )
            f.write("-" * 60 + "\n")

            f.write(
                f"Accuracy zero-shot: "
                f"{row['accuracy_zero']:.4f} "
                f"[{row['accuracy_zero_ci_low']:.4f}, "
                f"{row['accuracy_zero_ci_high']:.4f}]\n"
            )

            f.write(
                f"Accuracy 5-shot: "
                f"{row['accuracy_5shot']:.4f} "
                f"[{row['accuracy_5shot_ci_low']:.4f}, "
                f"{row['accuracy_5shot_ci_high']:.4f}]\n"
            )

            f.write(
                f"Delta accuracy: "
                f"{row['delta_accuracy']:+.4f} "
                f"[{row['delta_accuracy_ci_low']:+.4f}, "
                f"{row['delta_accuracy_ci_high']:+.4f}]\n"
            )

            f.write(
                f"Macro-F1 zero-shot: "
                f"{row['macro_f1_zero']:.4f} "
                f"[{row['macro_f1_zero_ci_low']:.4f}, "
                f"{row['macro_f1_zero_ci_high']:.4f}]\n"
            )

            f.write(
                f"Macro-F1 5-shot: "
                f"{row['macro_f1_5shot']:.4f} "
                f"[{row['macro_f1_5shot_ci_low']:.4f}, "
                f"{row['macro_f1_5shot_ci_high']:.4f}]\n"
            )

            f.write(
                f"Delta Macro-F1: "
                f"{row['delta_macro_f1']:+.4f} "
                f"[{row['delta_macro_f1_ci_low']:+.4f}, "
                f"{row['delta_macro_f1_ci_high']:+.4f}]\n"
            )

            f.write(
                f"Zero correct / 5 wrong: "
                f"{int(row['zero_correct_few_wrong'])}\n"
            )

            f.write(
                f"Zero wrong / 5 correct: "
                f"{int(row['zero_wrong_few_correct'])}\n"
            )

            f.write(
                f"McNemar exact p: "
                f"{row['mcnemar_exact_p']:.8f}\n"
            )

            f.write(
                f"McNemar Holm-adjusted p: "
                f"{row['mcnemar_holm_p']:.8f}\n"
            )

            f.write(
                f"Significant after Holm (alpha=0.05): "
                f"{bool(row['mcnemar_significant_0.05'])}\n\n"
            )

    print("=" * 90)
    print("HOLM-CORRECTED MCNEMAR RESULTS")
    print("=" * 90)

    for _, row in results_df.iterrows():
        print(
            f"{row['model']:18s} "
            f"raw p={row['mcnemar_exact_p']:.8f} | "
            f"Holm p={row['mcnemar_holm_p']:.8f} | "
            f"significant={bool(row['mcnemar_significant_0.05'])}"
        )

    print()
    print("Files saved:")
    print(csv_path)
    print(txt_path)


if __name__ == "__main__":
    main()