import numpy as np
import pandas as pd
import pytest

from dataset import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_RANGES,
    DatasetError,
    generate_synthetic_dataset,
    load_dataset,
    validate_dataset,
)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate_synthetic_dataset(n_samples=2000, random_state=7)


def test_generator_is_deterministic(df):
    again = generate_synthetic_dataset(n_samples=2000, random_state=7)
    pd.testing.assert_frame_equal(df, again)


def test_generator_changes_with_seed(df):
    other = generate_synthetic_dataset(n_samples=2000, random_state=8)
    assert not df.equals(other)


def test_columns_and_values_are_valid(df):
    assert list(df.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    for column, (low, high) in VALID_RANGES.items():
        assert df[column].between(low, high).all(), column
    assert set(df[TARGET_COLUMN]) == set(CLASS_LABELS)


def test_classes_are_reasonably_balanced(df):
    shares = df[TARGET_COLUMN].value_counts(normalize=True)
    assert shares.min() > 0.15, shares.to_dict()


def test_generator_covers_low_ends_of_the_api_range(df):
    # The API accepts attendance down to 0 and study hours down to 0; the model
    # should have seen low values rather than extrapolating from nothing.
    assert df["attendance_percentage"].min() < 30
    assert df["study_hours"].min() < 1


def test_generator_rejects_tiny_samples():
    with pytest.raises(DatasetError):
        generate_synthetic_dataset(n_samples=10)


def test_validate_accepts_generated_data(df):
    assert len(validate_dataset(df)) == len(df)


def test_validate_reports_missing_columns(df):
    with pytest.raises(DatasetError, match="missing required columns"):
        validate_dataset(df.drop(columns=["quiz_marks"]))


def test_validate_rejects_missing_values(df):
    broken = df.copy()
    broken.loc[0, "quiz_marks"] = np.nan
    with pytest.raises(DatasetError, match="missing values"):
        validate_dataset(broken)


def test_validate_rejects_out_of_range(df):
    broken = df.copy()
    broken.loc[0, "attendance_percentage"] = 150
    with pytest.raises(DatasetError, match="outside the valid range"):
        validate_dataset(broken)


def test_validate_rejects_non_numeric(df):
    broken = df.copy().astype({"study_hours": object})
    broken.loc[0, "study_hours"] = "lots"
    with pytest.raises(DatasetError, match="non-numeric"):
        validate_dataset(broken)


def test_validate_rejects_single_class(df):
    broken = df.copy()
    broken[TARGET_COLUMN] = "Average"
    with pytest.raises(DatasetError, match="at least two classes"):
        validate_dataset(broken)


def test_validate_drops_exact_duplicates(df):
    doubled = pd.concat([df, df.iloc[:50]], ignore_index=True)
    assert len(validate_dataset(doubled)) == len(df)


def test_load_dataset_roundtrip_and_missing_file(df, tmp_path):
    path = tmp_path / "students.csv"
    df.to_csv(path, index=False)
    assert len(load_dataset(path)) == len(df)
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.csv")
