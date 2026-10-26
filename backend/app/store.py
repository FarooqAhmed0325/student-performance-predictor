"""PredictionStore: writes prediction logs without ever hurting the API.

Pure Python (no SQLAlchemy import): the database specifics are injected as two small
functions, which keeps this logic unit-testable (tests/test_store.py) and keeps it apart
from the ORM code.

It solves three real problems:

1. **Late database.** If the database was down when the server booted, creating the table
   at startup failed. ``save`` retries the schema creation itself, so logging heals without
   a restart.
2. **Never raises.** It runs as a background task after the response is sent. A database
   problem is logged, never shown to the user, and cannot turn a good prediction into an error.
3. **Cooldown (a tiny circuit breaker).** During an outage every write would otherwise wait
   for the connection timeout in one of the server's limited worker threads, starving the
   prediction endpoint that shares them. After a failure the store skips the database for
   ``cooldown_seconds`` and drops those log rows (logging them as dropped), then tries again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

InitSchema = Callable[[], None]
WriteRow = Callable[[float, float, float, str], None]


class PredictionStore:
    def __init__(
        self,
        init_schema: InitSchema,
        write_row: WriteRow,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._init_schema = init_schema
        self._write_row = write_row
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._schema_ready = False
        self._blocked_until = 0.0
        self.dropped = 0  # rows skipped during cooldown (handy for tests and monitoring)

    @property
    def schema_ready(self) -> bool:
        return self._schema_ready

    def ensure_schema(self) -> bool:
        """Create the table if needed. Returns True when the schema is ready. Never raises."""
        with self._lock:
            if self._schema_ready:
                return True
            try:
                self._init_schema()
            except Exception:  # noqa: BLE001 - must never propagate into request handling
                logger.exception("Could not create/check database tables")
                return False
            self._schema_ready = True
            logger.info("Database schema is ready")
            return True

    def save(
        self, study_hours: float, attendance: float, quiz_marks: float, predicted_class: str
    ) -> bool:
        """Store one prediction. Returns True if it was written; never raises."""
        if self._clock() < self._blocked_until:
            self.dropped += 1
            return False
        try:
            if not self.ensure_schema():
                raise RuntimeError("database schema is not available")
            self._write_row(study_hours, attendance, quiz_marks, predicted_class)
            return True
        except Exception:  # noqa: BLE001 - background task: log and carry on
            self._blocked_until = self._clock() + self._cooldown_seconds
            logger.exception(
                "Could not store prediction log (the user still got their result). "
                "Pausing database writes for %.0f s.",
                self._cooldown_seconds,
            )
            return False
