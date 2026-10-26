"""Database layer tests. Need SQLAlchemy (skipped otherwise).

They run on in-memory SQLite. One optional test talks to a real PostgreSQL if you
set TEST_DATABASE_URL (use a throw-away database, never production).
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import func, inspect, select  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402

from app.config import Settings  # noqa: E402
from app.crud import build_store, create_prediction_log  # noqa: E402
from app.database import create_db_engine, create_session_factory, init_db  # noqa: E402
from app.models import PredictionLog  # noqa: E402


@pytest.fixture()
def engine():
    engine = create_db_engine(Settings(database_url="sqlite+pysqlite://"))
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def session_factory(engine):
    return create_session_factory(engine)


def row_count(session_factory) -> int:
    with session_factory() as session:
        return session.scalar(select(func.count()).select_from(PredictionLog))


def test_table_has_exactly_the_specified_columns(engine):
    columns = {c["name"] for c in inspect(engine).get_columns("prediction_logs")}
    assert columns == {
        "id", "study_hours", "attendance", "quiz_marks", "predicted_class", "created_at",
    }


def test_init_db_is_idempotent(engine):
    init_db(engine)
    init_db(engine)
    assert "prediction_logs" in inspect(engine).get_table_names()


def test_create_prediction_log_assigns_id_and_timestamp(session_factory):
    with session_factory() as session:
        row = create_prediction_log(
            session, study_hours=5.0, attendance=80.0, quiz_marks=70.0, predicted_class="Average"
        )
        assert row.id is not None
    with session_factory() as session:
        stored = session.get(PredictionLog, row.id)
        assert stored.created_at is not None
        assert stored.predicted_class == "Average"


@pytest.mark.parametrize(
    "values",
    [
        {"study_hours": 25.0, "attendance": 80.0, "quiz_marks": 70.0},
        {"study_hours": -1.0, "attendance": 80.0, "quiz_marks": 70.0},
        {"study_hours": 5.0, "attendance": 150.0, "quiz_marks": 70.0},
        {"study_hours": 5.0, "attendance": 80.0, "quiz_marks": 101.0},
    ],
)
def test_check_constraints_reject_out_of_range_rows(session_factory, values):
    with session_factory() as session:
        with pytest.raises(IntegrityError):
            create_prediction_log(session, predicted_class="Average", **values)
    assert row_count(session_factory) == 0


def test_store_saves_a_row(engine, session_factory):
    store = build_store(engine, session_factory)
    assert store.save(5.0, 80.0, 70.0, "Average") is True
    assert row_count(session_factory) == 1


def test_store_creates_the_table_on_first_save_if_startup_could_not():
    engine = create_db_engine(Settings(database_url="sqlite+pysqlite://"))  # no init_db() call
    try:
        factory = create_session_factory(engine)
        assert "prediction_logs" not in inspect(engine).get_table_names()
        assert build_store(engine, factory).save(5.0, 80.0, 70.0, "Average") is True
        assert "prediction_logs" in inspect(engine).get_table_names()
        assert row_count(factory) == 1
    finally:
        engine.dispose()


def test_store_never_raises_when_the_database_rejects_a_row(engine, session_factory, caplog):
    store = build_store(engine, session_factory)
    assert store.save(5.0, 150.0, 70.0, "Average") is False  # violates a CHECK constraint
    assert row_count(session_factory) == 0
    assert "Could not store prediction log" in caplog.text


def test_store_never_raises_when_sessions_cannot_be_opened(engine):
    def broken_factory():
        raise RuntimeError("down")

    assert build_store(engine, broken_factory).save(5.0, 80.0, 70.0, "Average") is False


def test_engine_requires_a_database_url():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        create_db_engine(Settings(database_url=None))


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to test against PostgreSQL"
)
def test_postgres_roundtrip():
    engine = create_db_engine(Settings(database_url=os.environ["TEST_DATABASE_URL"]))
    try:
        init_db(engine)
        factory = create_session_factory(engine)
        with factory() as session:
            row = create_prediction_log(
                session, study_hours=1.0, attendance=2.0, quiz_marks=3.0, predicted_class="At-Risk"
            )
            fetched = session.get(PredictionLog, row.id)
            assert fetched.created_at.tzinfo is not None  # timestamptz comes back timezone-aware
            session.delete(fetched)
            session.commit()
    finally:
        engine.dispose()
