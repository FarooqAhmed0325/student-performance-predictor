"""Endpoint tests using FastAPI's TestClient.

Needs FastAPI, SQLAlchemy and httpx (see requirements-dev.txt); skipped otherwise.
The app runs against an in-memory SQLite database, so no PostgreSQL is required.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from app.config import ConfigError, Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.ml import ModelLoadError  # noqa: E402
from app.models import PredictionLog  # noqa: E402
from app.routes import get_model_service, get_store  # noqa: E402
from app.store import PredictionStore  # noqa: E402

VALID = {"study_hours": 6.5, "attendance": 92.0, "quiz_marks": 81.0}
CLASSES = {"At-Risk", "Average", "Excellent"}


def count_logs(app) -> int:
    with app.state.session_factory() as session:
        return session.scalar(select(func.count()).select_from(PredictionLog))


def root_cause(error: BaseException) -> BaseException:
    """Unwrap exception groups some anyio/Starlette versions raise from lifespan."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


# ------------------------------------------------------------------------ health


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_name"] and body["version"]


def test_health_db_ok(client):
    response = client.get("/health/db")
    assert response.status_code == 200
    assert response.json() == {"database": "up"}


# ----------------------------------------------------------------------- predict


def test_predict_valid_payload(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in CLASSES
    assert 0 <= body["confidence"] <= 1
    assert set(body["probabilities"]) == CLASSES
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"study_hours": 0, "attendance": 0, "quiz_marks": 0},  # all zeros
        {"study_hours": 24, "attendance": 100, "quiz_marks": 100},  # upper bounds
        {"study_hours": 3, "attendance": 70, "quiz_marks": 55},  # integers, not floats
    ],
)
def test_predict_edge_case_payloads(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] in CLASSES


def test_predict_obvious_students(client):
    strong = client.post("/predict", json={"study_hours": 9, "attendance": 98, "quiz_marks": 95})
    weak = client.post("/predict", json={"study_hours": 0, "attendance": 0, "quiz_marks": 0})
    assert strong.json()["prediction"] == "Excellent"
    assert weak.json()["prediction"] == "At-Risk"


@pytest.mark.parametrize(
    ("payload", "bad_field"),
    [
        ({**VALID, "attendance": 150}, "attendance"),
        ({**VALID, "attendance": -1}, "attendance"),
        ({**VALID, "study_hours": 25}, "study_hours"),
        ({**VALID, "study_hours": -0.5}, "study_hours"),
        ({**VALID, "quiz_marks": 101}, "quiz_marks"),
        ({**VALID, "quiz_marks": "high"}, "quiz_marks"),
        ({**VALID, "quiz_marks": "80"}, "quiz_marks"),
        ({**VALID, "quiz_marks": None}, "quiz_marks"),
        ({**VALID, "attendance": True}, "attendance"),
        ({"study_hours": 5, "attendance": 80}, "quiz_marks"),  # missing field
        ({**VALID, "attendence": 90}, "attendence"),  # unknown (misspelt) field
    ],
)
def test_invalid_payload_is_rejected_with_422_and_not_stored(app, client, payload, bad_field):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    locations = [error["loc"] for error in response.json()["detail"]]
    assert ["body", bad_field] in locations
    assert count_logs(app) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"content": b"not json", "headers": {"content-type": "application/json"}},
        {"content": b"", "headers": {"content-type": "application/json"}},
        {"json": [1, 2, 3]},
        {"json": "text"},
        {"content": b'{"study_hours": NaN, "attendance": 80, "quiz_marks": 70}',
         "headers": {"content-type": "application/json"}},
    ],
)
def test_malformed_bodies_are_rejected_with_422(client, kwargs):
    response = client.post("/predict", **kwargs)
    assert response.status_code == 422


def test_wrong_method_and_unknown_route(client):
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404


# ---------------------------------------------------------------------- database


def test_prediction_is_stored_after_the_response(app, client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    # TestClient returns once the app (including background tasks) has finished.
    with app.state.session_factory() as session:
        rows = session.scalars(select(PredictionLog)).all()
    assert len(rows) == 1
    row = rows[0]
    assert (row.study_hours, row.attendance, row.quiz_marks) == (6.5, 92.0, 81.0)
    assert row.predicted_class == response.json()["prediction"]
    assert row.created_at is not None


def test_each_request_creates_one_row(app, client):
    for _ in range(3):
        assert client.post("/predict", json=VALID).status_code == 200
    assert count_logs(app) == 3


def test_database_failure_does_not_break_the_prediction(app, client, caplog):
    def broken_write(*row):
        raise RuntimeError("database is down")

    app.dependency_overrides[get_store] = lambda: PredictionStore(lambda: None, broken_write)
    try:
        response = client.post("/predict", json=VALID)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["prediction"] in CLASSES
    assert "Could not store prediction log" in caplog.text


# --------------------------------------------------------------- error handling


def test_model_failure_returns_safe_500_and_stores_nothing(app, client):
    class BrokenModel:
        def predict(self, *args):
            raise RuntimeError("secret internal detail: /srv/model.pkl")

    app.dependency_overrides[get_model_service] = lambda: BrokenModel()
    try:
        response = client.post("/predict", json=VALID)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed. Please try again later."}
    assert "secret" not in response.text
    assert count_logs(app) == 0


# --------------------------------------------------------------------------- CORS


def test_cors_preflight_allows_configured_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_headers_are_present_on_real_responses(client):
    response = client.post("/predict", json=VALID, headers={"Origin": "http://localhost:5173"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_does_not_allow_unknown_origin(client):
    response = client.options(
        "/predict",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in response.headers
    response = client.post("/predict", json=VALID, headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


# ----------------------------------------------------------- abuse protection


def test_rate_limit_returns_429_with_cors_headers_and_spares_other_routes(artifacts_dir):
    origin = "http://localhost:5173"
    limited_app = create_app(
        Settings(
            database_url="sqlite+pysqlite://",
            artifacts_dir=artifacts_dir,
            cors_origins=(origin,),
            rate_limit_per_minute=2,
            log_level="WARNING",
        )
    )
    with TestClient(limited_app) as limited_client:
        headers = {"Origin": origin}
        assert limited_client.post("/predict", json=VALID, headers=headers).status_code == 200
        assert limited_client.post("/predict", json=VALID, headers=headers).status_code == 200
        blocked = limited_client.post("/predict", json=VALID, headers=headers)
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1
        # Without CORS headers the browser would hide this response from the frontend.
        assert blocked.headers["access-control-allow-origin"] == origin
        assert limited_client.get("/health").status_code == 200
        assert limited_client.get("/docs").status_code == 200


def test_oversized_body_is_rejected_with_413(client):
    response = client.post("/predict", json={**VALID, "padding": "x" * 10_000})
    assert response.status_code == 413
    assert response.json() == {"detail": "Request body too large."}


# ------------------------------------------------------------------------- docs


def test_swagger_docs_and_openapi_schema_are_served(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "post" in schema["paths"]["/predict"]


# ----------------------------------------------------------------------- startup


def test_startup_fails_fast_without_database_url(artifacts_dir):
    app = create_app(Settings(database_url=None, artifacts_dir=artifacts_dir, log_level="WARNING"))
    with pytest.raises(Exception) as info:
        with TestClient(app):
            pass
    assert isinstance(root_cause(info.value), ConfigError)


def test_startup_fails_fast_when_artifacts_are_missing(tmp_path):
    app = create_app(
        Settings(database_url="sqlite+pysqlite://", artifacts_dir=tmp_path, log_level="WARNING")
    )
    with pytest.raises(Exception) as info:
        with TestClient(app):
            pass
    assert isinstance(root_cause(info.value), ModelLoadError)
