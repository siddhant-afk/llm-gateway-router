"""Shared fixtures. No test touches the network, a real Redis, or gateway.db."""

import os

# config.py reads the environment at import time, and load_dotenv() does not
# override existing values, so these must be set before any app import.
os.environ.update(
    GROQ_API_KEY="test-groq-key",
    GROQ_MODEL="groq-primary",
    GROQ_FALLBACK_MODEL="groq-backup",
    OPENROUTER_API_KEY="test-openrouter-key",
    OPENROUTER_MODEL="openrouter/free",
    GATEWAY_API_KEY="test-gateway-key",
    REDIS_URL="redis://redis.invalid:6379/0",
    DATABASE_URL="sqlite+aiosqlite:///:memory:",
    DEMO_MODE="false",
    CLIENT_IP_HEADER="",
    METRICS_TOKEN="",
)

import asyncio
import hashlib
import json
from types import SimpleNamespace

import fakeredis
import httpx
import pytest
import uvicorn
from sqlalchemy.ext.asyncio import create_async_engine

import main
import providers.base
from database import Base, SessionLocal, engine as real_engine
from db_models import APIClient
from router import ModelRouter


def completion(model, content="Hello!", total_tokens=10):
    return {
        "id": "upstream-id",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": total_tokens - 4,
            "completion_tokens": 4,
            "total_tokens": total_tokens,
        },
    }


def stream_chunk(model, text="", finish_reason=None, **extra):
    return {
        "id": "upstream-id",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}
        ],
        **extra,
    }


USAGE = completion("any")["usage"]


class FakeStream(httpx.AsyncByteStream):
    """A response body that notices when the gateway closes it."""

    def __init__(self, upstream, parts):
        self.upstream = upstream
        self.parts = parts
        self.closed = False

    def __aiter__(self):
        return self.parts

    async def aclose(self):
        if not self.closed:
            self.closed = True
            self.upstream.streams_closed += 1


class FakeUpstream:
    """Stands in for Groq and OpenRouter at the HTTP layer.

    A step is a status code, a (status code, headers) pair, an exception class,
    a JSON body for a 200, or "hang" to never answer.
    Models answer successfully unless told otherwise.

    For a streamed request, a step can also be a list of parts: text, a dict to
    send as an event, raw bytes, an exception class to raise, or an
    asyncio.Event to wait for.
    """

    def __init__(self):
        self.requests = []
        self.delay = 0
        self.streams_closed = 0
        self._queued = {}
        self._always = {}

    def queue(self, model, *steps):
        self._queued.setdefault(model, []).extend(steps)

    def always(self, model, step):
        self._always[model] = step

    @property
    def models_called(self):
        return [body["model"] for _, body in self.requests]

    async def handle(self, request):
        body = json.loads(request.content)
        model = body["model"]
        self.requests.append((request, body))

        if self.delay:
            await asyncio.sleep(self.delay)

        queued = self._queued.get(model)
        step = queued.pop(0) if queued else self._always.get(model, 200)

        if body.get("stream") and step == 200:
            step = ["Hel", "lo!", stream_chunk(model, "", "stop", usage=USAGE)]
        if isinstance(step, list):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=FakeStream(self, self._send_parts(model, step, request)),
            )
        if step == "hang":
            await asyncio.sleep(60)
        if isinstance(step, dict):
            return httpx.Response(200, json=step)
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("simulated failure", request=request)
        if step == 200:
            return httpx.Response(200, json=completion(model))
        status, headers = step if isinstance(step, tuple) else (step, {})
        return httpx.Response(status, headers=headers, json={"error": "simulated"})


    async def _send_parts(self, model, parts, request):
        for part in parts:
            if isinstance(part, asyncio.Event):
                await part.wait()
                continue
            if isinstance(part, type):
                raise part("simulated failure", request=request)
            if isinstance(part, str):
                part = stream_chunk(model, part)
            if isinstance(part, dict):
                part = f"data: {json.dumps(part)}\n\n".encode()
            yield part
        yield b"data: [DONE]\n\n"


@pytest.fixture
def upstream():
    return FakeUpstream()


@pytest.fixture
def sleeps(monkeypatch):
    """Make retry backoff instant, and record the delays that were requested."""
    recorded = []

    async def fake_sleep(delay):
        recorded.append(delay)

    monkeypatch.setattr(
        providers.base, "asyncio", SimpleNamespace(sleep=fake_sleep)
    )
    return recorded


@pytest.fixture
async def model_router(upstream, sleeps):
    transport = httpx.MockTransport(upstream.handle)
    async with httpx.AsyncClient(transport=transport) as http_client:
        yield ModelRouter(http_client)


@pytest.fixture
async def database(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    # Every module shares this sessionmaker, so rebinding it covers them all.
    SessionLocal.configure(bind=engine)
    yield SessionLocal
    SessionLocal.configure(bind=real_engine)
    await engine.dispose()


@pytest.fixture
def redis_server():
    """Set .connected = False to simulate a Redis outage."""
    return fakeredis.FakeServer()


@pytest.fixture
async def redis_client(redis_server):
    client = fakeredis.FakeAsyncRedis(server=redis_server, decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
async def api(database, redis_client, model_router, monkeypatch):
    """HTTP client for the real app, wired to the fakes above."""
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)

    async with main.app.router.lifespan_context(main.app):
        main.app.state.router = model_router
        # Unhandled errors become 500 responses, as they would under uvicorn.
        transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway"
        ) as client:
            yield client


@pytest.fixture
async def live_api(api):
    """The same app on a real server. The in-process client above only returns
    finished responses, so it can't test arrival times or disconnects."""
    server = uvicorn.Server(
        uvicorn.Config(main.app, port=0, lifespan="off", log_level="warning")
    )
    task = asyncio.create_task(server.serve())
    async with asyncio.timeout(5):
        while not server.started:
            await asyncio.sleep(0.01)

    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        yield client

    server.should_exit = True
    await task


@pytest.fixture
def make_client(database):
    """Create an API client; returns its id and ready-to-use auth headers."""

    async def create(name="client", **fields):
        fields.setdefault("requests_per_minute", 1000)
        key = f"gw_{name}"
        async with database() as session:
            record = APIClient(
                name=name,
                key_hash=hashlib.sha256(key.encode()).hexdigest(),
                **fields,
            )
            session.add(record)
            await session.commit()
            return SimpleNamespace(id=record.id, headers={"X-Gateway-Key": key})

    return create


@pytest.fixture
def chat(api):
    async def send(client, content="Hi", model="balanced", **extra):
        return await api.post(
            "/v1/chat/completions",
            headers=client.headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                **extra,
            },
        )

    return send
