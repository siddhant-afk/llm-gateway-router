"""Settings validation, startup checks and database failures."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from redis.exceptions import AuthenticationError
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import create_async_engine

import auth
import config
import main
from config import ConfigError
from database import SessionLocal, create_engine, engine

PROJECT = Path(__file__).resolve().parents[1]


async def start():
    async with main.app.router.lifespan_context(main.app):
        pass


# Settings


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"GROQ_API_KEY": None, "GROQ_MODEL": None, "GROQ_FALLBACK_MODEL": None},
        {"OPENROUTER_API_KEY": None},
        {"GROQ_MODEL": None},
        {"REDIS_URL": "rediss://user:secret@host:6380/1"},
        {"REDIS_URL": "unix:///tmp/redis.sock"},
    ],
)
def test_valid_settings_are_accepted(monkeypatch, changes):
    for name, value in changes.items():
        monkeypatch.setattr(config, name, value)

    config.validate_settings()


def test_all_problems_are_reported_together(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None)
    monkeypatch.setattr(config, "REDIS_URL", "localhost:6379")

    with pytest.raises(ConfigError) as error:
        config.validate_settings()

    assert "OPENROUTER_API_KEY" in str(error.value)
    assert "REDIS_URL" in str(error.value)


def test_groq_key_without_a_model_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "GROQ_MODEL", None)
    monkeypatch.setattr(config, "GROQ_FALLBACK_MODEL", None)

    with pytest.raises(ConfigError, match="GROQ_MODEL"):
        config.validate_settings()


@pytest.mark.parametrize("url", ["http://localhost", "redis://:secret@host:port"])
def test_bad_redis_url_is_rejected_without_showing_it(monkeypatch, url):
    monkeypatch.setattr(config, "REDIS_URL", url)

    with pytest.raises(ConfigError) as error:
        config.validate_settings()

    assert url not in str(error.value)


def test_blank_settings_count_as_missing(monkeypatch):
    monkeypatch.setenv("EXAMPLE", "  ")

    assert config._read("EXAMPLE") is None
    assert config._read("EXAMPLE", "default") == "default"


@pytest.mark.parametrize(
    "value, model", [("", "openrouter/free"), ("vendor/fast:free", "vendor/fast:free")]
)
def test_openrouter_model_can_be_chosen(value, model):
    result = subprocess.run(
        [sys.executable, "-c", "import config; print(config.OPENROUTER_MODEL)"],
        env={**os.environ, "OPENROUTER_MODEL": value},
        capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == model


def test_database_url_comes_from_the_environment():
    # Set in conftest.py, which also keeps the tests away from gateway.db.
    assert engine.url.database == ":memory:"


@pytest.mark.parametrize(
    "url, message",
    [
        ("not a url", "async driver"),
        ("sqlite:///./gateway.db", "async driver"),
        ("nonsense+driver://user:secret@host/db", "async driver"),
        ("mysql+asyncmy://user:secret@host/db", "asyncmy"),
    ],
)
def test_bad_database_url_is_rejected_without_showing_it(url, message):
    with pytest.raises(ConfigError, match=message) as error:
        create_engine(url)

    assert "secret" not in str(error.value)


# Startup checks


async def test_invalid_settings_stop_startup(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None)

    with pytest.raises(ConfigError, match="Invalid settings"):
        await start()


async def test_unreachable_redis_stops_startup(
    database, redis_client, redis_server, monkeypatch
):
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    monkeypatch.setattr(main, "REDIS_WAIT_SECONDS", 0)
    redis_server.connected = False

    with pytest.raises(ConfigError, match="REDIS_URL"):
        await start()


async def test_startup_waits_for_redis_to_wake_up(
    database, redis_client, redis_server, monkeypatch
):
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    redis_server.connected = False
    asyncio.get_running_loop().call_later(
        0.2, setattr, redis_server, "connected", True
    )

    async with asyncio.timeout(5):
        await start()


async def test_wrong_redis_password_is_reported_at_once(
    database, redis_client, monkeypatch
):
    async def refuse():
        raise AuthenticationError("wrong password")

    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    monkeypatch.setattr(redis_client, "ping", refuse)

    async with asyncio.timeout(5):
        with pytest.raises(ConfigError, match="AuthenticationError"):
            await start()


async def test_redis_may_wake_up_during_a_request(unused_tcp_port):
    async def answer(reader, writer):
        while received := await reader.read(1000):
            writer.write(b"+PONG\r\n" * received.count(b"*"))  # One per command.
        writer.close()

    client = main.connect_to_redis(f"redis://127.0.0.1:{unused_tcp_port}?protocol=2")
    waiting = asyncio.create_task(client.ping())
    await asyncio.sleep(0.2)
    assert not waiting.done()

    server = await asyncio.start_server(answer, "127.0.0.1", unused_tcp_port)
    async with asyncio.timeout(5):
        assert await waiting
    await client.aclose()
    server.close()


@pytest.mark.parametrize("url, keepalive", [
    ("redis://localhost:6379/0", False),
    ("rediss://localhost:6379/0", False),
    ("unix:///tmp/redis.sock", None),
])
async def test_redis_connections_let_services_sleep(url, keepalive):
    pool = main.connect_to_redis(url).connection_pool

    pool.make_connection()  # Fails if the connection type rejects an option.
    assert pool.connection_kwargs.get("socket_keepalive") is keepalive


@pytest.mark.parametrize(
    "break_database",
    [
        "DROP TABLE api_clients",
        "DROP TABLE usage_records",
        "ALTER TABLE api_clients DROP COLUMN requests_per_minute",
    ],
)
async def test_missing_migrations_stop_startup(
    database, redis_client, monkeypatch, break_database
):
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    async with database() as session:
        await session.execute(text(break_database))
        await session.commit()

    with pytest.raises(ConfigError, match="alembic upgrade head"):
        await start()


async def test_migrations_create_a_database_the_app_can_use(
    database, redis_client, monkeypatch, tmp_path
):
    # The % checks that Alembic accepts URL-encoded characters.
    url = f"sqlite+aiosqlite:///{tmp_path / 'fresh%20.db'}"
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "alembic", "upgrade", "head",
        cwd=PROJECT,
        env={**os.environ, "DATABASE_URL": url},
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await process.communicate()
    assert process.returncode == 0, stderr.decode()

    fresh_engine = create_async_engine(url)
    SessionLocal.configure(bind=fresh_engine)  # The database fixture resets this.
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    try:
        await start()
    finally:
        await fresh_engine.dispose()


# Database failures while running


@pytest.mark.parametrize(
    "failure",
    [
        OperationalError("SELECT", {}, Exception("disk I/O error")),
        ConnectionRefusedError("simulated outage"),
    ],
)
@pytest.mark.parametrize("module, path", [(auth, "/v1/models"), (main, "/v1/usage")])
async def test_database_failure_returns_503(
    api, make_client, monkeypatch, caplog, failure, module, path
):
    client = await make_client()

    def broken_session():
        raise failure

    monkeypatch.setattr(module, "SessionLocal", broken_session)
    monkeypatch.setattr(main.logger, "propagate", True)

    response = await api.get(path, headers=client.headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "The database is temporarily unavailable."}
    assert response.headers["X-Request-ID"] in caplog.text


async def test_quota_check_failure_does_not_call_a_model(
    chat, make_client, monkeypatch, upstream
):
    client = await make_client()

    def broken_session():
        raise OperationalError("SELECT", {}, Exception("disk I/O error"))

    monkeypatch.setattr(main, "SessionLocal", broken_session)

    assert (await chat(client)).status_code == 503
    assert upstream.requests == []
