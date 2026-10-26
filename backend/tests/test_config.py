import pytest

from app.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CORS_ORIGINS,
    ConfigError,
    Settings,
    normalize_database_url,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgres://u:p@host:5432/db", "postgresql+psycopg2://u:p@host:5432/db"),
        ("postgresql://u:p@host/db?sslmode=require", "postgresql+psycopg2://u:p@host/db?sslmode=require"),
        ("postgresql+psycopg2://u:p@host/db", "postgresql+psycopg2://u:p@host/db"),
        ("  postgres://u:p@host/db  ", "postgresql+psycopg2://u:p@host/db"),
        ("sqlite+pysqlite://", "sqlite+pysqlite://"),
    ],
)
def test_normalize_database_url(raw, expected):
    assert normalize_database_url(raw) == expected


def test_defaults_when_environment_is_empty():
    settings = Settings.from_env({})
    assert settings.database_url is None
    assert settings.cors_origins == DEFAULT_CORS_ORIGINS
    assert settings.artifacts_dir == DEFAULT_ARTIFACTS_DIR
    assert settings.log_level == "INFO"
    assert settings.db_pool_size == 5
    assert settings.db_connect_timeout == 10
    assert settings.max_body_bytes == 4096
    assert settings.rate_limit_per_minute == 60
    assert settings.db_write_cooldown == 30


def test_reads_values_from_environment():
    settings = Settings.from_env(
        {
            "DATABASE_URL": " postgres://u:p@h/db ",
            "CORS_ORIGINS": "https://a.example, https://b.example ,",
            "CORS_ORIGIN_REGEX": r"https://.*\.vercel\.app",
            "DB_POOL_SIZE": "8",
            "DB_CONNECT_TIMEOUT": "3",
            "MAX_BODY_BYTES": "1024",
            "RATE_LIMIT_PER_MINUTE": "0",
            "LOG_LEVEL": "debug",
            "ARTIFACTS_DIR": "/data/artifacts",
        }
    )
    assert settings.database_url == "postgres://u:p@h/db"
    assert settings.cors_origins == ("https://a.example", "https://b.example")
    assert settings.cors_origin_regex == r"https://.*\.vercel\.app"
    assert settings.db_pool_size == 8
    assert settings.db_connect_timeout == 3
    assert settings.max_body_bytes == 1024
    assert settings.rate_limit_per_minute == 0  # 0 means "disabled"
    assert settings.log_level == "DEBUG"
    assert str(settings.artifacts_dir) == "/data/artifacts"


def test_blank_values_fall_back_to_defaults():
    settings = Settings.from_env({"DATABASE_URL": "  ", "DB_POOL_SIZE": "", "CORS_ORIGINS": ""})
    assert settings.database_url is None
    assert settings.db_pool_size == 5
    assert settings.cors_origins == DEFAULT_CORS_ORIGINS


@pytest.mark.parametrize(
    "env",
    [
        {"CORS_ORIGINS": "*"},
        {"CORS_ORIGINS": "https://ok.example,*"},
        {"DB_POOL_SIZE": "many"},
        {"DB_POOL_SIZE": "0"},
        {"DB_MAX_OVERFLOW": "-1"},
        {"DB_CONNECT_TIMEOUT": "0"},
        {"RATE_LIMIT_PER_MINUTE": "-5"},
        {"MAX_BODY_BYTES": "lots"},
        {"LOG_LEVEL": "LOUD"},
    ],
)
def test_invalid_configuration_fails_fast(env):
    with pytest.raises(ConfigError):
        Settings.from_env(env)


def test_settings_are_immutable():
    settings = Settings.from_env({})
    with pytest.raises(AttributeError):
        settings.database_url = "x"  # type: ignore[misc]
