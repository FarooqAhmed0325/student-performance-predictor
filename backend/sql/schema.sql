-- Reference DDL for PostgreSQL. The app creates this table automatically at startup
-- (SQLAlchemy create_all); this file is for DBAs, manual setup and documentation.
CREATE TABLE IF NOT EXISTS prediction_logs (
    id               SERIAL PRIMARY KEY,
    study_hours      DOUBLE PRECISION NOT NULL,
    attendance       DOUBLE PRECISION NOT NULL,
    quiz_marks       DOUBLE PRECISION NOT NULL,
    predicted_class  VARCHAR(32)      NOT NULL,
    created_at       TIMESTAMPTZ      NOT NULL DEFAULT now(),
    CONSTRAINT ck_study_hours_range CHECK (study_hours >= 0 AND study_hours <= 24),
    CONSTRAINT ck_attendance_range  CHECK (attendance  >= 0 AND attendance  <= 100),
    CONSTRAINT ck_quiz_marks_range  CHECK (quiz_marks  >= 0 AND quiz_marks  <= 100)
);
CREATE INDEX IF NOT EXISTS ix_prediction_logs_created_at ON prediction_logs (created_at);
