"""Application settings, read from environment variables.

Nothing here touches the network or the disk, so importing this module is always
safe (tests rely on that). Secrets such as ``DATABASE_URL`` come from the
environment only; they are never hard-coded or committed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = BASE_DIR / "artifacts"
DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")


VALID_LOG_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def normalize_database_url(url: str) -> str:
    """Make provider-style URLs usable with SQLAlchemy + psycopg2.

    Hosting providers hand out ``postgres://`` or ``postgresql://`` URLs, but
    SQLAlchemy needs the driver named explicitly: ``postgresql+psycopg2://``.
    URLs that already name a driver (or are SQLite) are returned unchanged.
    """
    url = url.strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]
    return url


def _split_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _read_int(environ: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    raw = environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from error
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    # None means "not configured"; the app refuses to start in that case (see lifespan).
    database_url: str | None = None
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    cors_origin_regex: str | None = None
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout: int = 30
    db_pool_recycle: int = 1800
    db_connect_timeout: int = 10
    db_write_cooldown: int = 30
    max_body_bytes: int = 4096
    rate_limit_per_minute: int = 60
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        database_url = (env.get("DATABASE_URL") or "").strip() or None

        origins = _split_csv(env.get("CORS_ORIGINS")) or DEFAULT_CORS_ORIGINS
        if "*" in origins:
            raise ConfigError(
                "CORS_ORIGINS must list explicit origins; '*' is not allowed."
            )

        artifacts_dir = Path(env["ARTIFACTS_DIR"]) if env.get("ARTIFACTS_DIR") else DEFAULT_ARTIFACTS_DIR

        log_level = (env.get("LOG_LEVEL") or "INFO").strip().upper()
        if log_level not in VALID_LOG_LEVELS:
            raise ConfigError(f"LOG_LEVEL must be one of {VALID_LOG_LEVELS}, got {log_level!r}.")

        return cls(
            database_url=database_url,
            artifacts_dir=artifacts_dir,
            cors_origins=origins,
            cors_origin_regex=(env.get("CORS_ORIGIN_REGEX") or "").strip() or None,
            db_pool_size=_read_int(env, "DB_POOL_SIZE", 5, 1),
            db_max_overflow=_read_int(env, "DB_MAX_OVERFLOW", 10, 0),
            db_pool_timeout=_read_int(env, "DB_POOL_TIMEOUT", 30, 1),
            db_pool_recycle=_read_int(env, "DB_POOL_RECYCLE", 1800, 30),
            db_connect_timeout=_read_int(env, "DB_CONNECT_TIMEOUT", 10, 1),
            db_write_cooldown=_read_int(env, "DB_WRITE_COOLDOWN", 30, 0),
            max_body_bytes=_read_int(env, "MAX_BODY_BYTES", 4096, 0),  # 0 disables the limit
            rate_limit_per_minute=_read_int(env, "RATE_LIMIT_PER_MINUTE", 60, 0),  # 0 disables it
            log_level=log_level,
        )
