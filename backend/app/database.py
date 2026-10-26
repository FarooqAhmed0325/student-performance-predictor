"""Database engine, session factory and table creation (SQLAlchemy 2.0).

The engine owns a *connection pool*: a small set of open database connections
that requests borrow and return, instead of opening a new connection per request
(slow) or an unlimited number of them (can crash the database).
"""

from __future__ import annotations

import logging

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, normalize_database_url

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Parent class of all ORM models."""


def create_db_engine(settings: Settings) -> Engine:
    """Create the engine with connection pooling for PostgreSQL."""
    if not settings.database_url:
        raise ValueError("DATABASE_URL is not configured.")
    url = normalize_database_url(settings.database_url)

    if url.startswith("sqlite"):
        # SQLite is used only in automated tests. An in-memory database exists per
        # connection, so a single shared connection is required to keep the tables.
        return create_engine(
            url, connect_args={"check_same_thread": False}, poolclass=StaticPool
        )

    return create_engine(
        url,
        pool_size=settings.db_pool_size,  # connections kept open
        max_overflow=settings.db_max_overflow,  # extra connections allowed under load
        pool_timeout=settings.db_pool_timeout,  # seconds to wait for a free connection
        pool_recycle=settings.db_pool_recycle,  # replace connections older than this
        pool_pre_ping=True,  # test a connection before use; survives DB restarts/idle drops
        # Give up connecting after N seconds instead of hanging for minutes (a dead database
        # host would otherwise stall startup and every background write).
        connect_args={"connect_timeout": settings.db_connect_timeout},
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create missing tables. Safe to run repeatedly (existing tables are untouched).

    For a long-lived production system, manage schema changes with Alembic
    migrations instead of ``create_all``.
    """
    from app import models  # noqa: F401  (importing registers the tables on Base.metadata)

    Base.metadata.create_all(engine)
