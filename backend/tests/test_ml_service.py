import json
import warnings

import pytest

from app.ml import (
    EXPECTED_FEATURE_ORDER,
    METADATA_FILENAME,
    MODEL_FILENAME,
    ModelLoadError,
    ModelService,
)

# ------------------------------------------------------------------ predictions


def test_prediction_shape_and_consistency(model_service):
    result = model_service.predict(6.0, 85.0, 75.0)
    assert result.label in model_service.classes
    assert set(result.probabilities) == set(model_service.classes)
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    assert result.confidence == pytest.approx(max(result.probabilities.values()))
    assert result.probabilities[result.label] == pytest.approx(result.confidence)


def test_sanity_of_extreme_students(model_service):
    # Not a quality benchmark - just guards against swapped feature order,
    # a wrong scaler, or a label mix-up, which would flip these obvious cases.
    assert model_service.predict(9.0, 98.0, 95.0).label == "Excellent"
    assert model_service.predict(0.0, 0.0, 0.0).label == "At-Risk"
    assert model_service.predict(0.5, 40.0, 30.0).label == "At-Risk"


def test_all_zero_and_all_max_edge_cases(model_service):
    for values in [(0.0, 0.0, 0.0), (24.0, 100.0, 100.0)]:
        result = model_service.predict(*values)
        assert result.label in model_service.classes


def test_label_matches_the_models_own_predict(model_service):
    """The service derives the label from predict_proba (one model call instead of two).
    That must always equal what model.predict() returns; if someone swaps in a model type
    where the two can differ, this test fails and the shortcut must be revisited."""
    import numpy as np

    rng = np.random.default_rng(0)
    points = np.column_stack(
        [rng.uniform(0, 24, 120), rng.uniform(0, 100, 120), rng.uniform(0, 100, 120)]
    )
    expected = model_service._model.predict(model_service._scaler.transform(points))
    actual = [model_service.predict(*row).label for row in points]
    assert list(expected) == actual


def test_prediction_is_deterministic(model_service):
    first = model_service.predict(4.2, 77.7, 61.3)
    for _ in range(5):
        assert model_service.predict(4.2, 77.7, 61.3) == first


def test_prediction_emits_no_warnings(model_service):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model_service.predict(5.0, 80.0, 70.0)


def test_more_study_never_hurts_for_an_otherwise_identical_student(model_service):
    # Coarse monotonicity check along one axis (At-Risk probability should not rise
    # when study hours go from very low to high with everything else equal).
    low = model_service.predict(0.5, 85.0, 65.0).probabilities["At-Risk"]
    high = model_service.predict(9.0, 85.0, 65.0).probabilities["At-Risk"]
    assert high <= low


# ---------------------------------------------------------------------- loading


def test_loads_real_artifacts(model_service):
    assert model_service.classes == ["At-Risk", "Average", "Excellent"]
    assert model_service.model_name


def test_missing_directory_is_reported(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        ModelService.load(tmp_path / "does-not-exist")


def test_missing_model_file_is_reported(artifacts_copy):
    (artifacts_copy / MODEL_FILENAME).unlink()
    with pytest.raises(ModelLoadError, match="model.pkl"):
        ModelService.load(artifacts_copy)


def test_corrupted_model_is_detected_by_checksum(artifacts_copy):
    path = artifacts_copy / MODEL_FILENAME
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ModelLoadError, match="Checksum mismatch"):
        ModelService.load(artifacts_copy)


def _edit_metadata(directory, **changes):
    path = directory / METADATA_FILENAME
    metadata = json.loads(path.read_text())
    metadata.update(changes)
    path.write_text(json.dumps(metadata))


def test_feature_order_mismatch_is_refused(artifacts_copy):
    reordered = [EXPECTED_FEATURE_ORDER[1], EXPECTED_FEATURE_ORDER[0], EXPECTED_FEATURE_ORDER[2]]
    _edit_metadata(artifacts_copy, feature_order=reordered)
    with pytest.raises(ModelLoadError, match="Feature order"):
        ModelService.load(artifacts_copy)


def test_class_mismatch_is_refused(artifacts_copy):
    _edit_metadata(artifacts_copy, classes=["A", "B", "C"])
    with pytest.raises(ModelLoadError, match="classes"):
        ModelService.load(artifacts_copy)


def test_unsupported_metadata_version_is_refused(artifacts_copy):
    _edit_metadata(artifacts_copy, schema_version=99)
    with pytest.raises(ModelLoadError, match="schema_version"):
        ModelService.load(artifacts_copy)


def test_garbage_metadata_is_refused(artifacts_copy):
    (artifacts_copy / METADATA_FILENAME).write_text("{not json")
    with pytest.raises(ModelLoadError, match="Could not read"):
        ModelService.load(artifacts_copy)


def test_missing_checksum_entry_is_refused(artifacts_copy):
    _edit_metadata(artifacts_copy, files={})
    with pytest.raises(ModelLoadError, match="no checksum"):
        ModelService.load(artifacts_copy)
