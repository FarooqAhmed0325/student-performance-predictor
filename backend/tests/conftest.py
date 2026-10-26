"""Shared fixtures.

Tests that need FastAPI/SQLAlchemy use ``pytest.importorskip`` so the lighter
tests (schemas, config, model service) still run in minimal environments.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REAL_ARTIFACTS = BACKEND_DIR / "artifacts"


@pytest.fixture(scope="session")
def artifacts_dir() -> Path:
    """The committed, trained artifacts (read-only use)."""
    assert (REAL_ARTIFACTS / "metadata.json").is_file(), (
        "Artifacts missing. Run `python train.py` in model_training/ first."
    )
    return REAL_ARTIFACTS


@pytest.fixture()
def artifacts_copy(artifacts_dir: Path, tmp_path: Path) -> Path:
    """A throw-away copy tests may corrupt on purpose."""
    target = tmp_path / "artifacts"
    shutil.copytree(artifacts_dir, target)
    return target


@pytest.fixture(scope="session")
def model_service(artifacts_dir: Path):
    from app.ml import ModelService

    return ModelService.load(artifacts_dir)


@pytest.fixture()
def app(artifacts_dir: Path):
    pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    from app.config import Settings
    from app.main import create_app

    settings = Settings(
        database_url="sqlite+pysqlite://",  # in-memory database, fresh per app
        artifacts_dir=artifacts_dir,
        cors_origins=("http://localhost:5173",),
        log_level="WARNING",
    )
    return create_app(settings)


@pytest.fixture()
def client(app):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    # `with` runs the lifespan (model loading, table creation) like a real server.
    with TestClient(app) as test_client:
        yield test_client
