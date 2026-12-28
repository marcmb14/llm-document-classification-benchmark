import argparse
from collections import Counter
from datasets import load_dataset, load_dataset_builder


def print_separator(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_label_distribution(split_data, label_column: str, max_labels: int = 20) -> None:
    labels = split_data[label_column]
    counter = Counter(labels)

    print(f"\nLabel column used for distribution: {label_column}")
    print(f"Number of unique labels: {len(counter)}")
    print(f"Total examples counted: {sum(counter.values())}")

    print(f"\nTop {min(max_labels, len(counter))} labels by frequency:")
    for label, count in counter.most_common(max_labels):
        percentage = (count / len(split_data)) * 100
        print(f"- {label}: {count} examples ({percentage:.2f}%)")


def inspect_dataset(dataset_name: str, config_name: str | None = None, sample_size: int = 3) -> None:
    print_separator("DATASET INSPECTION")
    print(f"Dataset name: {dataset_name}")
    print(f"Config name: {config_name}")

    print_separator("BUILDER INFO")
    builder = load_dataset_builder(dataset_name, config_name) if config_name else load_dataset_builder(dataset_name)

    print(f"Description available: {bool(builder.info.description)}")
    print(f"Homepage: {builder.info.homepage}")
    print(f"License: {builder.info.license}")
    print(f"Citation available: {bool(builder.info.citation)}")

    print("\nFeatures:")
    print(builder.info.features)

    print_separator("LOADING DATASET")
    dataset = load_dataset(dataset_name, config_name) if config_name else load_dataset(dataset_name)

    print(dataset)

    print_separator("SPLITS AND COLUMNS")
    for split_name, split_data in dataset.items():
        print(f"\nSplit: {split_name}")
        print(f"Rows: {len(split_data)}")
        print(f"Columns: {split_data.column_names}")

    first_split = list(dataset.keys())[0]
    split_data = dataset[first_split]

    print_separator(f"SAMPLE EXAMPLES FROM SPLIT: {first_split}")
    n = min(sample_size, len(split_data))

    for i in range(n):
        print(f"\nExample {i}:")
        print(split_data[i])

    print_separator("LABEL INFORMATION")
    features = split_data.features

    class_label_columns = []
    for column_name, feature in features.items():
        if "ClassLabel" in str(type(feature)):
            class_label_columns.append(column_name)

    if class_label_columns:
        for label_column in class_label_columns:
            class_label = features[label_column]
            print(f"\nClassLabel column: {label_column}")
            print(f"Number of classes: {class_label.num_classes}")
            print(f"Class names: {class_label.names}")
            print_label_distribution(split_data, label_column)
    else:
        print("No ClassLabel column detected automatically.")

        if "label_text" in split_data.column_names:
            print("\nDetected manual label text column: label_text")
            unique_labels = sorted(set(split_data["label_text"]))
            print(f"Number of classes based on label_text: {len(unique_labels)}")
            print("Class names:")
            for label_name in unique_labels:
                print(f"- {label_name}")

            print_label_distribution(split_data, "label_text")

        elif "label" in split_data.column_names:
            print("\nDetected generic label column: label")
            print_label_distribution(split_data, "label")

        else:
            print("No obvious label column found. Manual inspection is required.")

    print_separator("INSPECTION COMPLETED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a Hugging Face dataset.")
    parser.add_argument("--dataset", required=True, help="Dataset name in Hugging Face.")
    parser.add_argument("--config", default=None, help="Optional dataset configuration name.")
    parser.add_argument("--sample-size", type=int, default=3, help="Number of examples to print.")

    args = parser.parse_args()

    inspect_dataset(
        dataset_name=args.dataset,
        config_name=args.config,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()