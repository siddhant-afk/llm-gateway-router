"""Model routing, retries, fallback and the circuit breaker."""

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

import circuit_breaker
import router as router_module
from circuit_breaker import CircuitOpenError
from router import ModelRouter, UnknownModelError
from schemas import ChatRequest

PRIMARY = "groq-primary"
BACKUP = "groq-backup"
OPENROUTER = "openrouter/free"

both_providers = pytest.mark.parametrize(
    "alias, model", [("balanced", PRIMARY), ("openrouter-free", OPENROUTER)]
)


def ask(model="balanced", **extra):
    return ChatRequest(
        model=model, messages=[{"role": "user", "content": "Hi"}], **extra
    )


# Routing


async def test_balanced_uses_the_primary_groq_model(model_router, upstream):
    result = await model_router.complete(ask(max_completion_tokens=50))

    request, body = upstream.requests[0]
    assert result.model == PRIMARY
    assert upstream.models_called == [PRIMARY]
    assert request.url.host == "api.groq.com"
    assert request.headers["Authorization"] == "Bearer test-groq-key"
    assert body["max_completion_tokens"] == 50
    assert "reasoning" not in body


async def test_openrouter_alias_goes_straight_to_openrouter(
    model_router, upstream
):
    await model_router.complete(ask("openrouter-free"))

    request, body = upstream.requests[0]
    assert upstream.models_called == [OPENROUTER]
    assert body["reasoning"] == {"effort": "low"}
    assert request.url.host == "openrouter.ai"
    assert request.headers["Authorization"] == "Bearer test-openrouter-key"


async def test_unknown_model_is_rejected(model_router, upstream):
    with pytest.raises(UnknownModelError):
        await model_router.complete(ask("nope"))

    assert upstream.requests == []


# Retries


@both_providers
@pytest.mark.parametrize(
    "failure",
    [
        429,
        500,
        502,
        503,
        504,
        httpx.ReadTimeout,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
    ],
)
async def test_temporary_failures_are_retried(
    model_router, upstream, sleeps, alias, model, failure
):
    upstream.queue(model, failure, failure)

    result = await model_router.complete(ask(alias))

    assert result.model == model
    assert upstream.models_called == [model] * 3
    assert 0.5 <= sleeps[0] <= 0.75
    assert 1.0 <= sleeps[1] <= 1.25


@both_providers
async def test_bad_request_is_neither_retried_nor_sent_to_fallback(
    model_router, upstream, alias, model
):
    upstream.always(model, 400)

    with pytest.raises(httpx.HTTPStatusError):
        await model_router.complete(ask(alias))

    assert upstream.models_called == [model]


async def test_openrouter_gives_up_after_three_attempts(model_router, upstream):
    upstream.always(OPENROUTER, 503)

    with pytest.raises(httpx.HTTPStatusError):
        await model_router.complete(ask("openrouter-free"))

    assert upstream.models_called == [OPENROUTER] * 3


async def test_short_retry_after_is_followed(model_router, upstream, sleeps):
    upstream.queue(PRIMARY, (429, {"Retry-After": "3"}))

    result = await model_router.complete(ask())

    assert result.model == PRIMARY
    assert 3 <= sleeps[0] <= 3.25


async def test_long_retry_after_moves_on_immediately(
    model_router, upstream, sleeps
):
    later = datetime.now(timezone.utc) + timedelta(minutes=5)
    upstream.always(PRIMARY, (429, {"Retry-After": "60"}))
    upstream.always(
        BACKUP, (429, {"Retry-After": format_datetime(later, usegmt=True)})
    )

    result = await model_router.complete(ask())

    assert result.model == OPENROUTER
    assert upstream.models_called == [PRIMARY, BACKUP, OPENROUTER]
    assert sleeps == []


@pytest.mark.parametrize("value", ["soon", "nan", ""])
async def test_unreadable_retry_after_uses_normal_backoff(
    model_router, upstream, sleeps, value
):
    upstream.queue(PRIMARY, (429, {"Retry-After": value}))

    await model_router.complete(ask())

    assert 0.5 <= sleeps[0] <= 0.75


async def test_error_inside_a_200_is_treated_as_a_failure(
    model_router, upstream
):
    upstream.queue(
        OPENROUTER, {"error": {"code": 502, "message": "Model is down"}}
    )

    result = await model_router.complete(ask("openrouter-free"))

    assert result.model == OPENROUTER
    assert upstream.models_called == [OPENROUTER] * 2


# Fallback


async def test_falls_back_to_the_second_groq_model(model_router, upstream):
    upstream.always(PRIMARY, 503)

    result = await model_router.complete(ask())

    assert result.model == BACKUP
    assert upstream.models_called == [PRIMARY] * 3 + [BACKUP]


async def test_falls_back_to_openrouter_when_groq_is_down(
    model_router, upstream
):
    upstream.always(PRIMARY, httpx.ConnectError)
    upstream.always(BACKUP, httpx.ConnectError)

    result = await model_router.complete(ask())

    assert result.model == OPENROUTER
    assert upstream.models_called == [PRIMARY] * 3 + [BACKUP] * 3 + [OPENROUTER]


async def test_missing_groq_key_uses_openrouter(upstream, sleeps, monkeypatch):
    monkeypatch.setattr(router_module, "GROQ_API_KEY", None)
    transport = httpx.MockTransport(upstream.handle)

    async with httpx.AsyncClient(transport=transport) as http_client:
        result = await ModelRouter(http_client).complete(ask())

    assert result.model == OPENROUTER


async def test_rejected_groq_key_falls_back(model_router, upstream):
    upstream.always(PRIMARY, 401)
    upstream.always(BACKUP, 401)

    assert (await model_router.complete(ask())).model == OPENROUTER


async def test_dropped_connection_falls_back(model_router, upstream):
    upstream.always(PRIMARY, httpx.RemoteProtocolError)

    assert (await model_router.complete(ask())).model == BACKUP


async def test_unexpected_response_falls_back(model_router, upstream):
    upstream.always(PRIMARY, {"error": {"message": "simulated"}})

    assert (await model_router.complete(ask())).model == BACKUP


# Time limit


async def test_a_hanging_model_leaves_time_for_fallback(model_router, upstream):
    model_router.total_timeout = 0.6
    upstream.delay = 0.05  # An instant answer would succeed with no time left.
    upstream.always(PRIMARY, "hang")

    result = await model_router.complete(ask())

    assert result.model == BACKUP


@both_providers
async def test_normal_requests_are_not_cut_off_for_being_slow(
    model_router, upstream, alias, model
):
    model_router.first_text_timeout = 0.05
    upstream.delay = 0.2

    result = await model_router.complete(ask(alias))

    assert result.model == model
    assert upstream.models_called == [model]


async def test_total_time_is_capped(model_router, upstream):
    model_router.total_timeout = 0.3
    for model in (PRIMARY, BACKUP, OPENROUTER):
        upstream.always(model, "hang")

    async with asyncio.timeout(2):
        with pytest.raises(httpx.TimeoutException):
            await model_router.complete(ask())

    assert upstream.models_called == [PRIMARY, BACKUP, OPENROUTER]


# Circuit breaker


async def open_breaker(model_router, upstream):
    for model in (PRIMARY, BACKUP, OPENROUTER):
        upstream.always(model, 503)
    for _ in range(3):
        with pytest.raises(httpx.HTTPStatusError):
            await model_router.complete(ask())
    upstream.requests.clear()


async def test_breaker_opens_after_three_failed_requests(model_router, upstream):
    await open_breaker(model_router, upstream)

    with pytest.raises(CircuitOpenError):
        await model_router.complete(ask())

    assert upstream.requests == []


@pytest.mark.parametrize("recovered", [True, False])
async def test_breaker_probes_after_the_timeout(
    model_router, upstream, monkeypatch, recovered
):
    now = 1000.0
    monkeypatch.setattr(circuit_breaker, "monotonic", lambda: now)
    await open_breaker(model_router, upstream)
    now += 15

    if recovered:
        upstream.always(PRIMARY, 200)
        await model_router.complete(ask())
        assert (await model_router.complete(ask())).model == PRIMARY
    else:
        with pytest.raises(httpx.HTTPStatusError):
            await model_router.complete(ask())
        with pytest.raises(CircuitOpenError):
            await model_router.complete(ask())


async def test_breaker_stops_calling_groq_during_a_groq_outage(
    model_router, upstream
):
    upstream.always(PRIMARY, 503)
    upstream.always(BACKUP, 503)
    for _ in range(3):
        await model_router.complete(ask())
    upstream.requests.clear()

    await model_router.complete(ask())

    assert upstream.models_called == [OPENROUTER]


async def test_bad_requests_do_not_open_the_breaker(model_router, upstream):
    upstream.queue(PRIMARY, 400, 400, 400)
    for _ in range(3):
        with pytest.raises(httpx.HTTPStatusError):
            await model_router.complete(ask())

    assert (await model_router.complete(ask())).model == PRIMARY


async def test_failing_primary_does_not_block_a_healthy_backup(
    model_router, upstream
):
    upstream.always(PRIMARY, 503)

    for _ in range(5):
        assert (await model_router.complete(ask())).model == BACKUP


async def test_openrouter_outage_does_not_block_groq(model_router, upstream):
    upstream.always(OPENROUTER, 503)
    for _ in range(3):
        with pytest.raises(httpx.HTTPStatusError):
            await model_router.complete(ask("openrouter-free"))

    with pytest.raises(CircuitOpenError):
        await model_router.complete(ask("openrouter-free"))
    assert (await model_router.complete(ask())).model == PRIMARY


@pytest.mark.parametrize("interruption", ["bad request", "cancelled"])
async def test_interrupted_probe_does_not_leave_the_breaker_stuck(
    model_router, upstream, monkeypatch, interruption
):
    now = 1000.0
    monkeypatch.setattr(circuit_breaker, "monotonic", lambda: now)
    await open_breaker(model_router, upstream)
    now += 15

    if interruption == "bad request":
        upstream.always(PRIMARY, 400)
        with pytest.raises(httpx.HTTPStatusError):
            await model_router.complete(ask())
    else:
        upstream.always(PRIMARY, "hang")
        task = asyncio.create_task(model_router.complete(ask()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    upstream.always(PRIMARY, 200)
    assert (await model_router.complete(ask())).model == PRIMARY


# How routing failures look to an API caller


async def test_unknown_model_returns_400(chat, make_client):
    response = await chat(await make_client(), model="nope")

    assert response.status_code == 400


@pytest.mark.parametrize(
    "failure, status",
    [(503, 502), (httpx.ReadTimeout, 504), ({"unexpected": True}, 502)],
)
async def test_total_provider_failure_status(
    chat, make_client, upstream, failure, status
):
    client = await make_client()
    for model in (PRIMARY, BACKUP, OPENROUTER):
        upstream.always(model, failure)

    response = await chat(client)

    assert response.status_code == status
    assert "Groq" not in response.json()["detail"]


async def test_open_breaker_returns_503(
    chat, make_client, model_router, upstream
):
    client = await make_client()
    await open_breaker(model_router, upstream)

    assert (await chat(client)).status_code == 503
