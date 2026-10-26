import json
import warnings

import joblib
import numpy as np
import pytest

from dataset import FEATURE_COLUMNS, generate_synthetic_dataset
from modeling import (
    BASELINE_NAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    SCALER_FILENAME,
    TrainingError,
    choose_model_name,
    evaluate,
    fit_final,
    split_data,
    train_and_export,
)


@pytest.fixture(scope="module")
def df():
    return generate_synthetic_dataset(n_samples=1200, random_state=3)


@pytest.fixture(scope="module")
def exported(df, tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metadata = train_and_export(
        df, out, random_state=3, data_source="synthetic", cv_folds=3, n_jobs=1
    )
    return out, metadata


def test_split_is_stratified_and_disjoint(df):
    x_train, x_test, y_train, y_test = split_data(df, test_size=0.25, random_state=1)
    assert len(x_train) + len(x_test) == len(df)
    assert x_train.shape[1] == len(FEATURE_COLUMNS)
    for label in np.unique(df["performance_category"]):
        share_all = (df["performance_category"] == label).mean()
        assert abs((y_train == label).mean() - share_all) < 0.02
        assert abs((y_test == label).mean() - share_all) < 0.03


def test_scaler_is_fit_on_training_data_only(df):
    x_train, x_test, y_train, _ = split_data(df, random_state=1)
    scaler, _ = fit_final("logistic_regression", {"C": 1.0}, x_train, y_train, random_state=1)
    np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0))
    full_mean = df[FEATURE_COLUMNS].to_numpy().mean(axis=0)
    assert not np.allclose(scaler.mean_, full_mean)  # would be equal if test rows leaked in


def test_final_forest_does_not_use_worker_threads(df):
    x_train, _, y_train, _ = split_data(df, random_state=1)
    _, model = fit_final("random_forest", {"max_depth": 4}, x_train, y_train, random_state=1)
    assert model.get_params()["n_jobs"] == 1


def test_choose_model_name():
    results = {
        BASELINE_NAME: {"cv_f1_macro_mean": 0.9},  # must never win
        "logistic_regression": {"cv_f1_macro_mean": 0.80},
        "random_forest": {"cv_f1_macro_mean": 0.85},
    }
    assert choose_model_name(results) == "random_forest"
    assert choose_model_name(results, "logistic_regression") == "logistic_regression"
    with pytest.raises(ValueError):
        choose_model_name(results, "xgboost")


def test_export_writes_all_files(exported):
    out, metadata = exported
    for name in (MODEL_FILENAME, SCALER_FILENAME, METADATA_FILENAME):
        assert (out / name).is_file(), name
    assert metadata["feature_order"] == FEATURE_COLUMNS
    assert metadata["classes"] == ["At-Risk", "Average", "Excellent"]
    assert json.loads((out / METADATA_FILENAME).read_text())["schema_version"] == 1
    assert not list(out.glob("*.tmp"))


def test_model_beats_baseline_clearly(exported):
    _, metadata = exported
    test, baseline = metadata["metrics"]["test"], metadata["metrics"]["baseline_test"]
    assert test["f1_macro"] > baseline["f1_macro"] + 0.3
    assert test["accuracy"] > 0.75


def test_exported_files_predict_without_feature_name_warnings(exported):
    out, _ = exported
    scaler = joblib.load(out / SCALER_FILENAME)
    model = joblib.load(out / MODEL_FILENAME)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any sklearn warning fails the test
        scaled = scaler.transform(np.array([[8.0, 95.0, 90.0], [0.0, 0.0, 0.0]]))
        predictions = model.predict(scaled)
        probabilities = model.predict_proba(scaled)
    assert list(predictions) == ["Excellent", "At-Risk"]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_metadata_checksums_match_files(exported):
    import hashlib

    out, metadata = exported
    for name, info in metadata["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == info["sha256"]


def test_evaluate_per_class_support_sums_to_rows(df):
    x_train, x_test, y_train, y_test = split_data(df, random_state=1)
    scaler, model = fit_final("random_forest", {"max_depth": 6}, x_train, y_train, 1)
    metrics = evaluate(scaler, model, x_test, y_test)
    assert sum(c["support"] for c in metrics["per_class"].values()) == len(y_test)
    assert np.sum(metrics["confusion_matrix"]["matrix"]) == len(y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_quality_gate_refuses_a_useless_model(df, tmp_path):
    shuffled = df.copy()
    shuffled["performance_category"] = np.random.default_rng(0).permutation(
        shuffled["performance_category"].to_numpy()
    )  # labels no longer relate to features
    with pytest.raises(TrainingError, match="Nothing was exported"):
        train_and_export(shuffled, tmp_path, random_state=3, cv_folds=3, n_jobs=1)
    assert not (tmp_path / MODEL_FILENAME).exists()
