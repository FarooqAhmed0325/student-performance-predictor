"""Dataset creation, loading and validation for the student performance model.

The project ships with a *synthetic* dataset generator because no real student
records are available. The generator encodes a plausible, partly non-linear rule
(see ``_performance_index``), so a model trained on it learns that rule, not
real-world behaviour. To train on real data, pass a CSV with the same columns to
``train.py --data``; ``validate_dataset`` checks it before training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# The order of FEATURE_COLUMNS is a contract: the scaler, the model and the
# backend must all use the same order. It is also stored in metadata.json.
FEATURE_COLUMNS: list[str] = ["study_hours", "attendance_percentage", "quiz_marks"]
TARGET_COLUMN: str = "performance_category"
CLASS_LABELS: list[str] = ["At-Risk", "Average", "Excellent"]

# Inclusive valid ranges. These mirror the backend's Pydantic validation.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "study_hours": (0.0, 24.0),
    "attendance_percentage": (0.0, 100.0),
    "quiz_marks": (0.0, 100.0),
}

MIN_ROWS_FOR_TRAINING = 100

# Cut-offs applied to the latent performance index (0-100).
_AT_RISK_BELOW = 48.0
_EXCELLENT_FROM = 68.0


class DatasetError(ValueError):
    """Raised when a dataset cannot be used for training."""


def _performance_index(
    study_hours: np.ndarray, attendance: np.ndarray, quiz_marks: np.ndarray
) -> np.ndarray:
    """Latent 0-100 score behind the labels.

    Study time only pays off in proportion to attendance (an interaction term),
    which is the kind of non-linear effect a Random Forest can capture and a
    plain linear model cannot represent exactly.
    """
    study_component = np.clip(study_hours / 8.0, 0.0, 1.0) * 100.0 * (attendance / 100.0)
    return 0.45 * quiz_marks + 0.20 * attendance + 0.35 * study_component


def generate_synthetic_dataset(
    n_samples: int = 3000, random_state: int = 42, noise_sd: float = 4.0
) -> pd.DataFrame:
    """Create a reproducible synthetic student dataset.

    ``noise_sd`` adds Gaussian noise to the latent score before labelling, so
    classes overlap near the boundaries (real data is never perfectly separable).
    """
    if n_samples < MIN_ROWS_FOR_TRAINING:
        raise DatasetError(
            f"n_samples must be at least {MIN_ROWS_FOR_TRAINING}, got {n_samples}."
        )
    rng = np.random.default_rng(random_state)

    # Daily study hours: right-skewed, mean about 4.5, capped at 12.
    study_hours = np.clip(rng.gamma(shape=3.2, scale=1.4, size=n_samples), 0.0, 12.0)
    # Attendance (%): most students attend a lot, with a long tail of low attenders
    # so the model also sees the low end of the range the API accepts.
    attendance = 100.0 * rng.beta(6.0, 2.0, size=n_samples)
    # Quiz marks rise with study time and attendance, plus individual variation.
    quiz_marks = np.clip(
        25.0
        + 4.0 * study_hours
        + 0.30 * attendance
        + rng.normal(0.0, 9.0, size=n_samples),
        0.0,
        100.0,
    )

    index = _performance_index(study_hours, attendance, quiz_marks)
    index = index + rng.normal(0.0, noise_sd, size=n_samples)

    labels = np.where(
        index < _AT_RISK_BELOW,
        "At-Risk",
        np.where(index >= _EXCELLENT_FROM, "Excellent", "Average"),
    )

    return pd.DataFrame(
        {
            "study_hours": study_hours.round(2),
            "attendance_percentage": attendance.round(2),
            "quiz_marks": quiz_marks.round(2),
            TARGET_COLUMN: labels,
        }
    )


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a dataset and return a cleaned copy.

    Checks: required columns, numeric types, no missing values, values inside the
    valid ranges, at least two classes, and a minimum row count. Exact duplicate
    rows are dropped. Raises ``DatasetError`` with a readable message otherwise.
    """
    required = [*FEATURE_COLUMNS, TARGET_COLUMN]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise DatasetError(f"Dataset is missing required columns: {missing_columns}")

    data = df[required].copy()

    for column in FEATURE_COLUMNS:
        converted = pd.to_numeric(data[column], errors="coerce")
        if converted.isna().sum() != data[column].isna().sum():
            raise DatasetError(f"Column '{column}' contains non-numeric values.")
        data[column] = converted.astype(float)

    if data.isna().any().any():
        counts = data.isna().sum()
        raise DatasetError(
            "Dataset contains missing values: "
            f"{counts[counts > 0].to_dict()}. Clean or impute them first."
        )

    for column, (low, high) in VALID_RANGES.items():
        out_of_range = ~data[column].between(low, high)
        if out_of_range.any():
            raise DatasetError(
                f"Column '{column}' has {int(out_of_range.sum())} value(s) outside "
                f"the valid range [{low}, {high}]."
            )

    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str).str.strip()
    if data[TARGET_COLUMN].nunique() < 2:
        raise DatasetError("The target column must contain at least two classes.")

    data = data.drop_duplicates().reset_index(drop=True)
    if len(data) < MIN_ROWS_FOR_TRAINING:
        raise DatasetError(
            f"Need at least {MIN_ROWS_FOR_TRAINING} usable rows, found {len(data)}."
        )
    return data


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV file and validate it."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise DatasetError(f"Dataset file not found: {csv_path}")
    return validate_dataset(pd.read_csv(csv_path))
