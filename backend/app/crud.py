"""Database write helpers."""

from __future__ import annotations

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import init_db
from app.models import PredictionLog
from app.store import PredictionStore


def create_prediction_log(
    session: Session,
    *,
    study_hours: float,
    attendance: float,
    quiz_marks: float,
    predicted_class: str,
) -> PredictionLog:
    """Insert one prediction row and commit."""
    row = PredictionLog(
        study_hours=study_hours,
        attendance=attendance,
        quiz_marks=quiz_marks,
        predicted_class=predicted_class,
    )
    session.add(row)
    session.commit()
    return row


def build_store(
    engine: Engine, session_factory: sessionmaker[Session], cooldown_seconds: float = 30.0
) -> PredictionStore:
    """Wire the database-free PredictionStore to the real engine and session factory.

    ``store.save`` runs as a background task after the HTTP response is sent. It opens its
    OWN session on purpose: a request-scoped session may already be closed by then.
    """

    def write_row(
        study_hours: float, attendance: float, quiz_marks: float, predicted_class: str
    ) -> None:
        with session_factory() as session:
            create_prediction_log(
                session,
                study_hours=study_hours,
                attendance=attendance,
                quiz_marks=quiz_marks,
                predicted_class=predicted_class,
            )

    return PredictionStore(
        init_schema=lambda: init_db(engine),
        write_row=write_row,
        cooldown_seconds=cooldown_seconds,
    )
