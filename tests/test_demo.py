import importlib.util
import json
from pathlib import Path

import httpx
import pytest

import config
import demo
import main
from router import ModelRouter

PRIMARY = "groq-primary"
BACKUP = "groq-backup"
OPENROUTER = "openrouter/free"
OUTAGE = {"X-Demo-Outage": "groq"}


@pytest.fixture
async def demo_api(database, redis_client, upstream, sleeps, monkeypatch):
    """The app as it is when started with DEMO_MODE on."""
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(main.redis, "from_url", lambda *a, **k: redis_client)
    spec = importlib.util.spec_from_file_location("demo_main", main.__file__)
    demo_main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_main)
    app = demo_main.app

    async with app.router.lifespan_context(app):
        # Keep the app's own hooks, but send its requests to the fake.
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(upstream.handle),
            event_hooks=app.state.http.event_hooks,
        ) as http_client:
            app.state.router = ModelRouter(http_client)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway"
            ) as client:
                yield client


def ask(api, client, content="Hi", headers=None, **extra):
    return api.post(
        "/v1/chat/completions",
        headers={**client.headers, **(headers or {})},
        json={
            "model": "balanced",
            "messages": [{"role": "user", "content": content}],
            **extra,
        },
    )


def trace_of(response):
    trace = json.loads(response.headers["X-Demo-Trace"])
    steps = [(s["provider"], s.get("model"), s["outcome"]) for s in trace["steps"]]
    return trace["cache"], steps


async def test_nothing_is_available_when_demo_mode_is_off(api, make_client, upstream):
    client = await make_client()

    response = await ask(api, client, headers=OUTAGE)

    assert (await api.get("/demo")).status_code == 404
    assert upstream.models_called == [PRIMARY]
    assert "X-Demo-Trace" not in response.headers
    assert not main.app.state.http.event_hooks["request"]


async def test_page_is_served_and_locked_down(demo_api):
    response = await demo_api.get("/demo")

    assert response.status_code == 200
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert "/demo" not in (await demo_api.get("/openapi.json")).json()["paths"]


def test_page_loads_nothing_from_other_sites():
    page = Path(demo.PAGE).read_text(encoding="utf-8")

    assert "http://" not in page and "https://" not in page
    assert "innerHTML" not in page  # Answers must only ever be added as text.


@pytest.mark.parametrize("stream", [False, True])
async def test_simulated_outage_uses_the_real_fallback(
    demo_api, make_client, upstream, stream
):
    client = await make_client()

    response = await ask(demo_api, client, headers=OUTAGE, stream=stream)

    assert response.status_code == 200
    assert OPENROUTER in response.text
    assert upstream.models_called == [OPENROUTER]
    assert trace_of(response) == (
        "miss",
        [("groq", PRIMARY, "ConnectError")] * 3
        + [("groq", BACKUP, "ConnectError")] * 3
        + [("openrouter", OPENROUTER, "200")],
    )


async def test_outage_only_affects_the_request_that_asks_for_it(
    demo_api, make_client
):
    client = await make_client()

    await ask(demo_api, client, "one", headers=OUTAGE)
    response = await ask(demo_api, client, "two")

    assert trace_of(response) == ("miss", [("groq", PRIMARY, "200")])


async def test_open_breaker_and_cache_are_shown(demo_api, make_client):
    client = await make_client()
    for number in range(3):
        await ask(demo_api, client, f"question {number}", headers=OUTAGE)

    skipped = await ask(demo_api, client, "question 4", headers=OUTAGE)
    cached = await ask(demo_api, client, "question 4", headers=OUTAGE)

    assert trace_of(skipped) == (
        "miss",
        [("groq", None, "circuit_open"), ("openrouter", OPENROUTER, "200")],
    )
    assert trace_of(cached) == ("hit", [])


async def test_failed_request_still_shows_its_route(demo_api, make_client, upstream):
    client = await make_client()
    upstream.always(OPENROUTER, 503)

    response = await ask(demo_api, client, headers=OUTAGE)

    assert response.status_code == 502
    assert len(trace_of(response)[1]) == 9
