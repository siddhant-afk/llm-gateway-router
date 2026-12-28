import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import text

import config
import demo
import main
import visitors
from db_models import DemoUsage
from router import ModelRouter

PRIMARY = "groq-primary"
BACKUP = "groq-backup"
OPENROUTER = "openrouter/free"
OUTAGE = {"X-Demo-Outage": "groq"}


@asynccontextmanager
async def running_demo(redis_client, upstream, monkeypatch, public):
    """The app as it is when started with DEMO_MODE on."""
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "PUBLIC_DEMO", public)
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


@pytest.fixture
async def demo_api(database, redis_client, upstream, sleeps, monkeypatch):
    async with running_demo(redis_client, upstream, monkeypatch, False) as client:
        yield client


@pytest.fixture
async def public_api(database, redis_client, upstream, sleeps, monkeypatch):
    monkeypatch.setattr(visitors, "CLIENT_IP_HEADER", "X-Real-IP")
    async with running_demo(redis_client, upstream, monkeypatch, True) as client:
        yield client


async def visit(api, address="1.1.1.1"):
    """Start the public demo; returns a client, like make_client."""
    where = {"X-Real-IP": address}
    response = await api.post("/demo/key", headers=where)
    assert response.status_code == 200, response.text
    return SimpleNamespace(
        headers={"X-Gateway-Key": response.json()["key"], **where}
    )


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


async def test_outages_do_not_open_the_breaker_for_anyone_else(
    demo_api, make_client
):
    unlucky, other = await make_client("unlucky"), await make_client("other")
    for number in range(4):
        await ask(demo_api, unlucky, f"question {number}", headers=OUTAGE)

    for client in (unlucky, other):
        response = await ask(demo_api, client, "no outage")
        assert trace_of(response) == ("miss", [("groq", PRIMARY, "200")])

    response = await ask(demo_api, other, "own outage", headers=OUTAGE)
    assert ("groq", PRIMARY, "ConnectError") in trace_of(response)[1]


async def test_only_recent_outage_breakers_are_kept(
    demo_api, make_client, monkeypatch
):
    monkeypatch.setattr(demo, "MAX_OUTAGE_ROUTERS", 1)
    first, second = await make_client("first"), await make_client("second")
    for number in range(3):
        await ask(demo_api, first, f"question {number}", headers=OUTAGE)
    await ask(demo_api, second, headers=OUTAGE)

    response = await ask(demo_api, first, "again", headers=OUTAGE)

    assert ("groq", None, "circuit_open") not in trace_of(response)[1]


# Public demo


@pytest.mark.parametrize("value, modes", [
    ("", "False False"), ("nonsense", "False False"),
    ("true", "True False"), ("Public", "True True"),
])
def test_demo_mode_setting(value, modes):
    result = subprocess.run(
        [sys.executable, "-c",
         "import config; print(config.DEMO_MODE, config.PUBLIC_DEMO)"],
        env={**os.environ, "DEMO_MODE": value},
        capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == modes


async def test_keys_are_only_given_out_by_the_public_demo(demo_api, public_api):
    assert (await demo_api.post("/demo/key")).status_code == 404
    assert "<body>" in (await demo_api.get("/demo")).text
    assert '<body data-public="1000">' in (await public_api.get("/demo")).text


@pytest.mark.parametrize("headers", [{}, OUTAGE])
async def test_visitor_can_use_the_demo(public_api, upstream, headers):
    visitor = await visit(public_api)

    response = await ask(public_api, visitor, headers=headers, stream=True)
    usage = await public_api.get("/v1/usage", headers=visitor.headers)

    assert response.status_code == 200
    assert usage.json()["request_count"] == 1
    assert upstream.requests[-1][1]["max_completion_tokens"] == 1500


@pytest.mark.parametrize("asked, sent", [(50, 50), (9000, 1500)])
async def test_visitor_answers_are_kept_short(public_api, upstream, asked, sent):
    await ask(public_api, await visit(public_api), max_completion_tokens=asked)

    assert upstream.requests[0][1]["max_completion_tokens"] == sent


@pytest.mark.parametrize("extra", [
    {"model": "openrouter-free"},
    {"content": "x" * 1001},
    {"messages": [{"role": "user", "content": "x" * 600}] * 2},
    {"messages": [{"role": "user", "content": "x"}] * 11},
])
async def test_visitor_requests_are_restricted(public_api, upstream, extra):
    response = await ask(public_api, await visit(public_api), **extra)

    assert response.status_code == 400
    assert not upstream.requests


async def test_prompts_are_limited_for_each_address(
    public_api, upstream, monkeypatch
):
    monkeypatch.setattr(visitors, "PROMPTS_PER_DAY", 2)
    visitor = await visit(public_api)
    await ask(public_api, visitor, "one")
    await ask(public_api, visitor, "one")  # From the cache, so not counted.
    await ask(public_api, visitor, "two")

    blocked = await ask(public_api, visitor, "three")
    new_key = await ask(public_api, await visit(public_api), "three")
    cached = await ask(public_api, visitor, "one")
    elsewhere = await ask(public_api, await visit(public_api, "2.2.2.2"), "three")

    assert [blocked.status_code, new_key.status_code] == [429, 429]
    assert int(blocked.headers["Retry-After"]) > 86_000
    assert [cached.status_code, elsewhere.status_code] == [200, 200]
    assert len(upstream.requests) == 3


@pytest.mark.parametrize("kind, headers, other", [
    ("prompt", {}, OUTAGE), ("outage", OUTAGE, {}),
])
async def test_everyone_shares_the_daily_caps(
    public_api, make_client, redis_client, monkeypatch, kind, headers, other
):
    monkeypatch.setitem(visitors.DAILY_CAPS, kind, 2)
    people = [await visit(public_api, f"1.1.1.{number}") for number in range(4)]
    for person in people[:2]:
        assert (await ask(public_api, person, headers=headers)).status_code == 200
    await redis_client.flushall()  # As when Redis restarts.

    blocked = await ask(public_api, people[2], headers=headers)
    other_kind = await ask(public_api, people[3], headers=other)
    owner = await ask(public_api, await make_client(), headers=headers)

    assert blocked.status_code == 429
    assert 0 < int(blocked.headers["Retry-After"]) <= 86_400
    assert [other_kind.status_code, owner.status_code] == [200, 200]


async def test_caps_start_again_each_day(public_api, database, monkeypatch):
    monkeypatch.setitem(visitors.DAILY_CAPS, "prompt", 1)
    async with database() as session:
        session.add(DemoUsage(day="2020-01-01", kind="prompt", count=1))
        session.add(DemoUsage(day="2020-01-02", kind="prompt", count=0))
        await session.commit()
    visitor = await visit(public_api)

    first = await ask(public_api, visitor, "one")
    second = await ask(public_api, visitor, "two")

    assert [first.status_code, second.status_code] == [200, 429]


async def test_simultaneous_requests_cannot_exceed_a_cap(database, monkeypatch):
    monkeypatch.setitem(visitors.DAILY_CAPS, "prompt", 5)

    results = await asyncio.gather(
        *(visitors._reserve("prompt", "Full") for _ in range(12)),
        return_exceptions=True,
    )

    assert results.count(None) == 5
    assert [r.status_code for r in results if r is not None] == [429] * 7


async def test_new_visitors_are_limited(public_api, monkeypatch):
    monkeypatch.setattr(visitors, "KEYS_PER_HOUR", 1)
    monkeypatch.setitem(visitors.DAILY_CAPS, "visitor", 2)

    async def status(address):
        headers = {"X-Real-IP": address}
        return (await public_api.post("/demo/key", headers=headers)).status_code

    assert await status("1.1.1.1") == 200
    assert await status("1.1.1.1") == 429
    assert await status("2.2.2.2") == 200
    assert await status("3.3.3.3") == 429


@pytest.mark.parametrize("header, sent, expected", [
    (None, "9.9.9.9", "10.0.0.1"),  # Callers can't choose their own address.
    ("X-Real-IP", "9.9.9.9", "9.9.9.9"),
    ("X-Real-IP", "::ffff:9.9.9.9", "9.9.9.9"),
    ("X-Real-IP", "2001:db8:1:2:3::4", "2001:db8:1:2::/64"),
    ("X-Real-IP", "made up", "unknown"),
    ("X-Real-IP", None, "unknown"),
])
def test_address_used_for_limits(monkeypatch, header, sent, expected):
    monkeypatch.setattr(visitors, "CLIENT_IP_HEADER", header)
    request = SimpleNamespace(
        headers=httpx.Headers({"X-Real-IP": sent} if sent else {}),
        client=SimpleNamespace(host="10.0.0.1"),
    )

    assert visitors._address(request) == expected


async def test_missing_migration_stops_the_public_demo(
    database, redis_client, upstream, sleeps, monkeypatch
):
    async with database() as session:
        await session.execute(text("DROP TABLE demo_usage"))
        await session.commit()

    async with running_demo(redis_client, upstream, monkeypatch, False):
        pass  # A private demo doesn't need the table.

    with pytest.raises(config.ConfigError, match="demo_usage.*alembic upgrade"):
        async with running_demo(redis_client, upstream, monkeypatch, True):
            pass


async def test_metrics_are_off_in_a_public_demo(demo_api, public_api):
    assert (await demo_api.get("/metrics")).status_code == 200
    assert (await public_api.get("/metrics")).status_code == 404


async def test_public_address_opens_the_demo(demo_api, public_api):
    assert (await public_api.get("/")).headers["Location"] == "/demo"
    assert (await demo_api.get("/")).status_code == 404


async def test_redis_failure_stops_new_visitors(public_api, redis_server):
    redis_server.connected = False

    assert (await public_api.post("/demo/key")).status_code == 503
