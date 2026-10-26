"""HTTP endpoints."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy import text

from app import __version__
from app.ml import ModelService
from app.schemas import (
    DatabaseHealthResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.store import PredictionStore

logger = logging.getLogger(__name__)
router = APIRouter()


# Dependencies: small functions FastAPI calls for us. Tests can replace them with
# `app.dependency_overrides[...]`, which keeps the endpoints easy to test.
def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_store(request: Request) -> PredictionStore:
    return request.app.state.store


ModelServiceDep = Annotated[ModelService, Depends(get_model_service)]
StoreDep = Annotated[PredictionStore, Depends(get_store)]


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health(service: ModelServiceDep) -> HealthResponse:
    """Liveness check. Does not touch the database, so a database blip never
    makes the platform restart a healthy API."""
    return HealthResponse(model_loaded=True, model_name=service.model_name, version=__version__)


@router.get(
    "/health/db",
    response_model=DatabaseHealthResponse,
    responses={503: {"description": "Database unreachable"}},
    tags=["health"],
)
def health_db(request: Request) -> DatabaseHealthResponse:
    """Readiness check for the database connection."""
    try:
        with request.app.state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        logger.exception("Database health check failed")
        raise HTTPException(status_code=503, detail="Database unavailable.") from None
    return DatabaseHealthResponse()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"description": "Invalid input (out-of-range, missing or non-numeric field)"},
        500: {"description": "Prediction failed"},
    },
    tags=["prediction"],
)
def predict(
    payload: PredictionRequest,
    background_tasks: BackgroundTasks,
    service: ModelServiceDep,
    store: StoreDep,
) -> PredictionResponse:
    """Predict a student's performance category.

    Declared with ``def`` (not ``async def``) on purpose: model inference is
    blocking CPU work, and FastAPI runs ``def`` endpoints in a worker thread so
    other requests (such as health checks) are not stalled meanwhile.
    """
    try:
        result = service.predict(payload.study_hours, payload.attendance, payload.quiz_marks)
    except Exception:
        # Log the real error for developers; show the client a safe, generic message.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction failed. Please try again later."
        ) from None

    # Runs after the response is sent, so the user does not wait for the database.
    background_tasks.add_task(
        store.save,
        payload.study_hours,
        payload.attendance,
        payload.quiz_marks,
        result.label,
    )
    return PredictionResponse(
        prediction=result.label,
        confidence=result.confidence,
        probabilities=result.probabilities,
    )
