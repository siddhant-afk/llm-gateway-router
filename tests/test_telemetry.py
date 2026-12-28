"""Request logs and the /metrics endpoint."""

import logging

import httpx
import pytest
from prometheus_client import REGISTRY

import main
from telemetry import log_event

PRIMARY = "groq-primary"
BACKUP = "groq-backup"
OPENROUTER = "openrouter/free"


@pytest.fixture
def logs(caplog, monkeypatch):
    """Return logged messages that start with the given event name."""
    monkeypatch.setattr(main.logger, "propagate", True)

    def matching(event):
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith(event)]

    return matching


@pytest.fixture
def increase():
    """Metrics are global, so compare against their values at the first call."""
    start = {}

    def since_start(name, **labels):
        key = (name, *sorted(labels.items()))
        value = REGISTRY.get_sample_value(name, labels) or 0
        return value - start.setdefault(key, value)

    return since_start


def assert_fields(message, *fields):
    parts = message.split(" ")
    for field in fields:
        assert field in parts, f"{field} not in: {message}"


async def test_a_simple_request_is_logged(chat, make_client, logs):
    client = await make_client()

    response = await chat(client)

    request_id = f"request_id={response.headers['X-Request-ID']}"
    [attempt] = logs("provider attempt")
    [summary] = logs("request completed")
    assert_fields(
        attempt, request_id, "provider=groq", f"model={PRIMARY}",
        "attempt=1", "outcome=200",
    )
    assert_fields(
        summary, request_id, "status_code=200", f"client_id={client.id}",
        "route=balanced", "cache=miss", "provider=groq", f"model={PRIMARY}",
        "attempts=1", "fallback=false",
    )
    assert "duration_ms=" in attempt and "duration_ms=" in summary


async def test_retries_and_fallback_are_logged(chat, make_client, upstream, logs):
    client = await make_client()
    upstream.always(PRIMARY, 503)
    upstream.always(BACKUP, httpx.ReadTimeout)

    await chat(client)

    attempts = logs("provider attempt")
    assert len(attempts) == 7
    assert_fields(attempts[2], f"model={PRIMARY}", "attempt=3", "outcome=503")
    assert_fields(attempts[3], f"model={BACKUP}", "attempt=1", "outcome=ReadTimeout")

    failures = logs("model failed")
    assert_fields(failures[0], f"model={PRIMARY}", "error=HTTPStatusError")
    assert_fields(failures[1], f"model={BACKUP}", "error=ReadTimeout")

    [summary] = logs("request completed")
    assert_fields(
        summary, "provider=openrouter", f"model={OPENROUTER}",
        "attempts=7", "fallback=true",
    )


async def test_retries_and_fallback_are_counted(
    chat, make_client, upstream, increase
):
    client = await make_client()
    upstream.always(PRIMARY, 503)
    upstream.always(BACKUP, 503)

    def counts():
        return [
            increase("gateway_provider_attempts_total",
                     provider="groq", model=PRIMARY, outcome="503"),
            increase("gateway_provider_retries_total", provider="groq", model=PRIMARY),
            increase("gateway_provider_attempts_total",
                     provider="openrouter", model=OPENROUTER, outcome="200"),
            increase("gateway_provider_retries_total",
                     provider="openrouter", model=OPENROUTER),
            increase("gateway_fallbacks_total", route="balanced", provider="openrouter"),
            increase("gateway_provider_attempt_duration_seconds_count",
                     provider="groq", model=PRIMARY),
        ]

    counts()
    await chat(client)

    assert counts() == [3, 2, 1, 0, 1, 3]


async def test_first_choice_is_not_counted_as_a_fallback(
    chat, make_client, increase
):
    client = await make_client()
    increase("gateway_fallbacks_total", route="balanced", provider="groq")

    await chat(client)

    assert increase("gateway_fallbacks_total", route="balanced", provider="groq") == 0


async def test_skipped_provider_is_recorded(
    chat, make_client, upstream, logs, increase
):
    client = await make_client()
    upstream.always(PRIMARY, 503)
    upstream.always(BACKUP, 503)
    increase("gateway_provider_skips_total", provider="groq")

    for number in range(4):
        await chat(client, f"question {number}")

    assert increase("gateway_provider_skips_total", provider="groq") == 1
    [skipped] = logs("provider skipped")
    assert_fields(skipped, "provider=groq", "reason=circuit_open")
    assert_fields(logs("request completed")[-1], "attempts=1", "fallback=true")


async def test_timed_out_attempt_is_recorded(
    chat, make_client, model_router, upstream, logs
):
    client = await make_client()
    model_router.total_timeout = 0.6
    upstream.always(PRIMARY, "hang")

    await chat(client)

    assert_fields(logs("provider attempt")[0], "outcome=CancelledError")


async def test_cache_results_are_recorded(chat, make_client, logs, increase):
    client = await make_client()

    def counts():
        return [
            increase("gateway_cache_lookups_total", result=result)
            for result in ("hit", "miss")
        ]

    counts()
    await chat(client)
    await chat(client)

    assert counts() == [1, 1]
    cached = logs("request completed")[1]
    assert_fields(cached, "cache=hit", f"model={PRIMARY}")
    assert "attempts=" not in cached


async def test_metrics_endpoint_has_no_client_details(api, chat, make_client):
    client = await make_client("secret-name")
    await chat(client, "private question", model="made-up-model")
    await chat(client, "private question")

    response = await api.get("/metrics")

    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/plain")
    assert "gateway_provider_attempts_total{" in response.text
    for text in ("secret-name", "private question", "made-up-model", "client_id"):
        assert text not in response.text


async def test_unknown_paths_share_one_label(api, increase):
    labels = {"method": "GET", "path": "unmatched", "status": "404"}
    increase("gateway_http_requests_total", **labels)

    await api.get("/random-1")
    await api.get("/random-2")

    assert increase("gateway_http_requests_total", **labels) == 2


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_built_in_pages_are_counted_by_path(api, increase, path):
    labels = {"method": "GET", "path": path, "status": "200"}
    increase("gateway_http_requests_total", **labels)

    await api.get(path)

    assert increase("gateway_http_requests_total", **labels) == 1


async def test_http_requests_are_counted_by_route(api, make_client, increase):
    client = await make_client()
    labels = {"method": "GET", "path": "/v1/models", "status": "200"}
    increase("gateway_http_requests_total", **labels)
    increase("gateway_http_request_duration_seconds_count", path="/v1/models")

    await api.get("/v1/models", headers=client.headers)

    assert increase("gateway_http_requests_total", **labels) == 1
    assert increase(
        "gateway_http_request_duration_seconds_count", path="/v1/models"
    ) == 1


async def test_unhandled_errors_are_logged_and_counted(
    api, chat, make_client, model_router, monkeypatch, logs, increase
):
    client = await make_client()
    labels = {"method": "POST", "path": "/v1/chat/completions", "status": "500"}
    increase("gateway_http_requests_total", **labels)

    async def broken(request):
        raise RuntimeError("bug")

    monkeypatch.setattr(model_router, "complete", broken)

    assert (await chat(client)).status_code == 500
    assert increase("gateway_http_requests_total", **labels) == 1
    [failed] = logs("request failed")
    assert_fields(failed, "status_code=500", "route=balanced")


async def test_caller_text_cannot_fake_log_fields(chat, make_client, logs):
    client = await make_client()

    await chat(client, model="x\nINFO: request completed provider=fake")

    [summary] = logs("request completed")
    assert "\n" not in summary
    assert 'route="x\\nINFO: request completed provider=fake"' in summary


def test_missing_fields_are_left_out(logs):
    log_event(logging.INFO, "example", present=1, missing=None)

    assert logs("example") == ["example present=1"]


@pytest.mark.parametrize("sent, status", [
    (None, 401), ("Bearer wrong", 401), ("s3cret", 401), ("Bearer s3cret\u00e9", 401),
    ("Bearer s3cret", 200),
])
async def test_metrics_can_need_a_token(api, monkeypatch, sent, status):
    monkeypatch.setattr(main, "METRICS_TOKEN", "s3cret")
    headers = {"Authorization": sent.encode()} if sent else {}

    response = await api.get("/metrics", headers=headers)

    assert response.status_code == status
    assert ("gateway_http_requests_total" in response.text) is (status == 200)
