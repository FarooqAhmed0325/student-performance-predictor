"""PredictionStore tests: pure Python, no database needed."""

from __future__ import annotations

import logging

from app.store import PredictionStore


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Spy:
    """Records calls to init_schema/write_row and can be told to fail."""

    def __init__(self) -> None:
        self.init_calls = 0
        self.rows: list[tuple] = []
        self.fail_init = False
        self.fail_write = False

    def init_schema(self) -> None:
        self.init_calls += 1
        if self.fail_init:
            raise ConnectionError("database unreachable")

    def write_row(self, *row) -> None:
        if self.fail_write:
            raise ConnectionError("connection lost")
        self.rows.append(row)


def make_store(spy: Spy | None = None, cooldown: float = 30.0):
    spy = spy or Spy()
    clock = FakeClock()
    return PredictionStore(spy.init_schema, spy.write_row, cooldown_seconds=cooldown, clock=clock), spy, clock


def test_saves_a_row_and_creates_the_schema_once():
    store, spy, _ = make_store()
    assert store.save(6.5, 92.0, 81.0, "Excellent") is True
    assert store.save(1.0, 50.0, 40.0, "At-Risk") is True
    assert spy.rows == [(6.5, 92.0, 81.0, "Excellent"), (1.0, 50.0, 40.0, "At-Risk")]
    assert spy.init_calls == 1  # not re-checked on every request
    assert store.schema_ready


def test_ensure_schema_can_be_called_up_front_at_startup():
    store, spy, _ = make_store()
    assert store.ensure_schema() is True
    assert store.save(1, 1, 1, "Average") and spy.init_calls == 1


def test_startup_failure_is_logged_not_raised_and_heals_on_a_later_save(caplog):
    store, spy, clock = make_store()
    spy.fail_init = True
    with caplog.at_level(logging.ERROR):
        assert store.ensure_schema() is False  # the database was down at boot
    assert "Could not create/check database tables" in caplog.text
    assert not store.schema_ready

    spy.fail_init = False  # the database comes back
    assert store.save(5, 80, 70, "Average") is True  # table is created lazily now
    assert store.schema_ready and spy.rows == [(5, 80, 70, "Average")]


def test_write_failure_never_raises_and_logs_an_error(caplog):
    store, spy, _ = make_store()
    spy.fail_write = True
    with caplog.at_level(logging.ERROR):
        assert store.save(5, 80, 70, "Average") is False
    assert "Could not store prediction log" in caplog.text
    assert spy.rows == []


def test_cooldown_skips_the_database_after_a_failure_then_recovers():
    store, spy, clock = make_store(cooldown=30)
    spy.fail_write = True
    assert store.save(1, 1, 1, "A") is False  # the failure that starts the cooldown

    spy.fail_write = False
    clock.now += 10
    assert store.save(2, 2, 2, "B") is False  # still cooling down: dropped without touching the DB
    assert store.save(3, 3, 3, "C") is False
    assert store.dropped == 2 and spy.rows == []

    clock.now += 21  # 31 s after the failure
    assert store.save(4, 4, 4, "D") is True
    assert spy.rows == [(4, 4, 4, "D")]


def test_a_failure_during_cooldown_recovery_starts_a_new_cooldown():
    store, spy, clock = make_store(cooldown=30)
    spy.fail_write = True
    store.save(1, 1, 1, "A")
    clock.now += 31
    assert store.save(2, 2, 2, "B") is False  # tried again, failed again
    clock.now += 5
    assert store.save(3, 3, 3, "C") is False and store.dropped == 1  # cooling down again


def test_schema_failure_inside_save_also_triggers_cooldown():
    store, spy, clock = make_store(cooldown=30)
    spy.fail_init = True
    assert store.save(1, 1, 1, "A") is False
    init_calls_after_first = spy.init_calls
    assert store.save(2, 2, 2, "B") is False  # skipped: no new connection attempt
    assert spy.init_calls == init_calls_after_first


def test_zero_cooldown_retries_every_time():
    store, spy, _ = make_store(cooldown=0)
    spy.fail_write = True
    store.save(1, 1, 1, "A")
    spy.fail_write = False
    assert store.save(2, 2, 2, "B") is True
