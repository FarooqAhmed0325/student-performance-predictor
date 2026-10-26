"""ORM models: Python classes mapped to PostgreSQL tables."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PredictionLog(Base):
    """One row per served prediction: the inputs and the model's answer.

    Kept for auditing and as future training data. The CHECK constraints repeat
    the API's validation rules so bad rows cannot enter the table even if some
    other code path writes to it.
    """

    __tablename__ = "prediction_logs"
    __table_args__ = (
        CheckConstraint("study_hours >= 0 AND study_hours <= 24", name="ck_study_hours_range"),
        CheckConstraint("attendance >= 0 AND attendance <= 100", name="ck_attendance_range"),
        CheckConstraint("quiz_marks >= 0 AND quiz_marks <= 100", name="ck_quiz_marks_range"),
        Index("ix_prediction_logs_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_hours: Mapped[float] = mapped_column(Float, nullable=False)
    attendance: Mapped[float] = mapped_column(Float, nullable=False)
    quiz_marks: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:  # helpful in logs and the Python shell
        return f"<PredictionLog id={self.id} class={self.predicted_class!r}>"
