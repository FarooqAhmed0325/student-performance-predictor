"""Request and response schemas (Pydantic v2).

FastAPI validates every incoming body against ``PredictionRequest`` before the
endpoint runs. Invalid input never reaches the model: the client gets a
``422 Unprocessable Entity`` response that names the offending field.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Features describing one student.

    ``strict=True`` means JSON numbers only: ``"5"`` (a string), ``true`` and
    ``null`` are rejected instead of being silently converted. ``extra="forbid"``
    rejects unknown fields so typos such as ``attendence`` are caught early.
    NaN and infinity are rejected too.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [{"study_hours": 6.5, "attendance": 92.0, "quiz_marks": 81.0}]
        },
    )

    study_hours: float = Field(
        ...,
        ge=0,
        le=24,
        allow_inf_nan=False,
        description="Average hours of study per day (0-24).",
    )
    attendance: float = Field(
        ...,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="Attendance percentage (0-100).",
    )
    quiz_marks: float = Field(
        ...,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="Average quiz marks as a percentage (0-100).",
    )


class PredictionResponse(BaseModel):
    """Prediction returned to the client."""

    prediction: str = Field(..., description="Predicted performance category.")
    confidence: float = Field(
        ..., ge=0, le=1, description="Model probability for the predicted category."
    )
    probabilities: dict[str, float] = Field(
        ..., description="Model probability for every category (sums to 1)."
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    model_name: str
    version: str


class DatabaseHealthResponse(BaseModel):
    database: Literal["up"] = "up"
