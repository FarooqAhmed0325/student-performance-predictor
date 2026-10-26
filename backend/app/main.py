"""FastAPI application factory.

Run locally:   uvicorn app.main:app --reload --env-file .env
Run in prod:   uvicorn app.main:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.config import ConfigError, Settings
from app.crud import build_store
from app.database import create_db_engine, create_session_factory
from app.middleware import configure_middleware
from app.ml import ModelService
from app.routes import router

logger = logging.getLogger(__name__)

DESCRIPTION = """
Predicts a student's performance category (**At-Risk**, **Average** or **Excellent**)
from study hours, attendance and quiz marks.

The model is trained on **synthetic** data: this service is a portfolio/demo project
and must not be used to make real decisions about students.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Pass ``settings`` explicitly in tests."""
    settings = settings or Settings.from_env()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Startup: runs once, before the first request.
        if not settings.database_url:
            raise ConfigError(
                "DATABASE_URL is not set. Copy backend/.env.example to backend/.env "
                "and fill it in (see README)."
            )
        app.state.settings = settings
        # Load the scaler and model ONCE; every request reuses these objects.
        # A bad/missing artifact raises here, so the server refuses to start.
        app.state.model_service = ModelService.load(settings.artifacts_dir)

        engine = create_db_engine(settings)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.store = build_store(
            engine, app.state.session_factory, cooldown_seconds=settings.db_write_cooldown
        )
        # Create the table now. If the database is unreachable the server still starts
        # (predictions work without it); the store retries creating the table later, by
        # itself, the next time it saves a prediction. It logs the problem and never raises.
        app.state.store.ensure_schema()

        yield

        # Shutdown: close pooled connections cleanly.
        engine.dispose()

    app = FastAPI(
        title="Student Performance Predictor API",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )

    # Rate limit + body-size limit + CORS (CORS outermost; see app/middleware.py for why).
    configure_middleware(
        app,
        cors_origins=settings.cors_origins,
        cors_origin_regex=settings.cors_origin_regex,
        max_body_bytes=settings.max_body_bytes,
        rate_limit_per_minute=settings.rate_limit_per_minute,
    )
    app.include_router(router)
    return app


# Module-level instance for `uvicorn app.main:app`. Creating it only reads
# environment variables; the database/model are touched at startup, not import.
app = create_app()
