
import pandas as pd
from pathlib import Path
from src.feature_extraction import extract_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "url_features.csv"
)


def validate_dataset(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset cannot be empty.")

    cleaned_data = data.copy()

    # Do NOT remove duplicate feature rows.
    # Different URLs can legitimately have identical features.

    cleaned_data = cleaned_data.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    numerical_columns = cleaned_data.select_dtypes(
        include=["number"]
    ).columns

    for column in numerical_columns:
        if cleaned_data[column].isna().any():
            cleaned_data[column] = cleaned_data[column].fillna(
                cleaned_data[column].median()
            )

    return cleaned_data


def split_features_target(data, target_column="label"):
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.empty or X.shape[1] == 0:
        raise ValueError("No feature columns found.")

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    return X, y


def prepare_dataset(
    input_path=RAW_DATA_PATH,
    output_path=PROCESSED_DATA_PATH
):
    print("Loading raw dataset...")

    data = pd.read_csv(
        input_path,
        usecols=["URL", "label"]
    )

    data = data.dropna(subset=["URL", "label"])

    # Remove only duplicate original URLs.
    data = data.drop_duplicates(subset=["URL"])

    print(f"URLs to process: {len(data)}")

    feature_rows = []

    for index, row in enumerate(
        data.itertuples(index=False),
        start=1
    ):
        features = extract_features(row.URL)

        # Original dataset: 1 = legitimate, 0 = phishing.
        # Project convention: 0 = legitimate, 1 = phishing.
        features["label"] = 1 - int(row.label)

        feature_rows.append(features)

        if index % 25000 == 0:
            print(f"Processed {index} URLs...")

    processed = pd.DataFrame(feature_rows)
    processed = validate_dataset(processed)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed.to_csv(output_path, index=False)

    print("\nDataset preparation complete!")
    print(f"Total processed URLs: {len(processed)}")
    print(f"Number of features: {len(processed.columns) - 1}")
    print("\nLabel distribution:")
    print(processed["label"].value_counts().sort_index())
    print(f"\nSaved to: {output_path}")

    return processed


if __name__ == "__main__":
    prepare_dataset()
