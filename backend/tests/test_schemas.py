import pytest
from pydantic import ValidationError

from app.schemas import PredictionRequest, PredictionResponse

VALID = {"study_hours": 6.5, "attendance": 92.0, "quiz_marks": 81.0}


def make(**overrides):
    return PredictionRequest(**{**VALID, **overrides})


def error_fields(exc: ValidationError) -> set[str]:
    return {str(error["loc"][0]) for error in exc.errors()}


def test_valid_payload_is_accepted():
    request = PredictionRequest(**VALID)
    assert (request.study_hours, request.attendance, request.quiz_marks) == (6.5, 92.0, 81.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"study_hours": 0, "attendance": 0, "quiz_marks": 0},
        {"study_hours": 24, "attendance": 100, "quiz_marks": 100},
        {"study_hours": 24.0, "attendance": 100.0, "quiz_marks": 100.0},
    ],
)
def test_inclusive_boundaries_are_accepted(payload):
    PredictionRequest(**payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("study_hours", -0.01),
        ("study_hours", 24.01),
        ("attendance", -1),
        ("attendance", 150),
        ("quiz_marks", -5),
        ("quiz_marks", 100.5),
    ],
)
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(ValidationError) as info:
        make(**{field: value})
    assert error_fields(info.value) == {field}


@pytest.mark.parametrize("field", ["study_hours", "attendance", "quiz_marks"])
@pytest.mark.parametrize("value", ["5", "abc", True, False, None, [1], {"a": 1}])
def test_wrong_types_are_rejected(field, value):
    # Strings (even numeric ones), booleans and null are not silently converted.
    with pytest.raises(ValidationError) as info:
        make(**{field: value})
    assert error_fields(info.value) == {field}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_infinity_are_rejected(value):
    with pytest.raises(ValidationError):
        make(attendance=value)


def test_missing_fields_are_reported():
    with pytest.raises(ValidationError) as info:
        PredictionRequest(study_hours=5)
    assert error_fields(info.value) == {"attendance", "quiz_marks"}


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError) as info:
        PredictionRequest(**VALID, attendence=90)
    assert "attendence" in error_fields(info.value)


def test_json_payload_is_validated_the_same_way():
    PredictionRequest.model_validate_json('{"study_hours": 5, "attendance": 80, "quiz_marks": 70}')
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate_json('{"study_hours": "5", "attendance": 80, "quiz_marks": 70}')
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate_json('{"study_hours": NaN, "attendance": 80, "quiz_marks": 70}')


def test_response_confidence_must_be_a_probability():
    PredictionResponse(prediction="Average", confidence=0.5, probabilities={"Average": 0.5})
    with pytest.raises(ValidationError):
        PredictionResponse(prediction="Average", confidence=1.5, probabilities={})
