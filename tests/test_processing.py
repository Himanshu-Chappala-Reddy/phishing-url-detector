
import pandas as pd
import pytest

from src.preprocessing import (
    validate_dataset,
    split_features_target,
)


def test_validate_dataset_removes_missing_values():
    data = pd.DataFrame({
        "url_length": [20, None, 40],
        "count_dots": [1, 2, 3],
        "label": [0, 1, 0],
    })

    cleaned = validate_dataset(data)

    assert cleaned["url_length"].isna().sum() == 0


def test_validate_dataset_preserves_duplicate_feature_rows():
    data = pd.DataFrame({
        "url_length": [20, 20],
        "count_dots": [2, 2],
        "label": [0, 0],
    })

    cleaned = validate_dataset(data)

    assert len(cleaned) == 2


def test_validate_dataset_rejects_empty_data():
    with pytest.raises(ValueError):
        validate_dataset(pd.DataFrame())


def test_split_features_target():
    data = pd.DataFrame({
        "url_length": [20, 40],
        "count_dots": [1, 3],
        "label": [0, 1],
    })

    X, y = split_features_target(data)

    assert "label" not in X.columns
    assert list(y) == [0, 1]


def test_split_features_target_rejects_missing_label():
    data = pd.DataFrame({
        "url_length": [20, 40],
    })

    with pytest.raises(ValueError):
        split_features_target(data)
