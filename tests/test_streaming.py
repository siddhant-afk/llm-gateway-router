import asyncio
import json

import httpx
import pytest
from prometheus_client import REGISTRY
from sqlalchemy import select

import circuit_breaker
import main
import quota_lock
from conftest import USAGE, stream_chunk
from db_models import UsageRecord
from quota_lock import client_quota_lock

PRIMARY = "groq-primary"
BACKUP = "groq-backup"
OPENROUTER = "openrouter/free"

END = stream_chunk(PRIMARY, "", "stop", usage=USAGE)


def never():
    return asyncio.Event()


def events_in(text):
    """Parse server-sent events, checking the framing on the way."""
    parts = text.split("\n\n")
    assert parts.pop() == ""
    assert all(part.startswith("data: ") for part in parts)
    data = [part.removeprefix("data: ") for part in parts]
    return [item if item == "[DONE]" else json.loads(item) for item in data]


def text_in(events):
    return "".join(
        choice["delta"].get("content", "")
        for event in events
        if event != "[DONE]"
        for choice in event.get("choices", [])
    )


@pytest.fixture
def stream(chat):
    async def send(client, content="Hi", **extra):
        response = await chat(client, content, stream=True, **extra)
        assert response.status_code == 200, response.text
        return response, events_in(response.text)

    return send


@pytest.fixture
def usage_records(database):
    async def read():
        async with database() as session:
            return list(await session.scalars(select(UsageRecord)))

    return read


@pytest.fixture
def summary(caplog, monkeypatch):
    """The latest request summary line."""
    monkeypatch.setattr(main.logger, "propagate", True)

    def read():
        return [
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith("request completed")
        ][-1].split(" ")

    return read


async def eventually(check):
    async with asyncio.timeout(3):
        while not await check():
            await asyncio.sleep(0.01)


# Format


async def test_answer_is_sent_as_openai_style_events(stream, make_client, upstream):
    response, events = await stream(await make_client())

    assert response.headers["Content-Type"].startswith("text/event-stream")
    assert response.headers["X-Cache-Status"] == "MISS"
    assert response.headers["X-Request-ID"]
    assert [e if e == "[DONE]" else e["choices"][0] for e in events] == [
        {"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None},
        {"index": 0, "delta": {"content": "lo!"}, "finish_reason": None},
        {"index": 0, "delta": {}, "finish_reason": "stop"},
        "[DONE]",
    ]
    assert {e["object"] for e in events[:-1]} == {"chat.completion.chunk"}
    assert {e["model"] for e in events[:-1]} == {PRIMARY}
    assert upstream.requests[0][1]["stream"] is True


async def test_usage_is_sent_when_asked_for(stream, make_client):
    _, events = await stream(
        await make_client(), stream_options={"include_usage": True}
    )

    assert events[-2]["choices"] == []
    assert events[-2]["usage"] == USAGE
    assert events[-1] == "[DONE]"


@pytest.mark.parametrize(
    "ending",
    [
        [END],
        [stream_chunk(PRIMARY, "", "stop", x_groq={"id": "x", "usage": USAGE})],
        # OpenRouter repeats the finish reason on its usage event.
        [stream_chunk(PRIMARY, "", "stop"), END],
        [stream_chunk(PRIMARY, "", "stop"), {**END, "choices": []}],
    ],
    ids=["same event", "groq", "openrouter", "openai"],
)
async def test_reported_usage_is_recorded(
    stream, make_client, upstream, usage_records, ending
):
    upstream.queue(PRIMARY, ["Hello", *ending])

    _, events = await stream(await make_client())

    finishes = [e for e in events[:-1] if e["choices"][0]["finish_reason"]]
    assert len(finishes) == 1
    [record] = await usage_records()
    assert (record.model, record.total_tokens) == (PRIMARY, 10)


async def test_awkward_framing_is_understood(stream, make_client, upstream):
    text = json.dumps(stream_chunk(PRIMARY, "a\u2028b"), ensure_ascii=False).encode()
    upstream.queue(
        PRIMARY,
        [
            b": OPENROUTER PROCESSING\n\n",
            b"data: " + text[:25],
            text[25:] + b"\r\n\r\n",
            b"data:" + json.dumps(END).encode() + b"\n\n",
        ],
    )

    _, events = await stream(await make_client())

    assert text_in(events) == "a\u2028b"
    assert events[-1] == "[DONE]"


async def test_empty_answer_is_still_well_formed(stream, make_client, upstream):
    upstream.queue(PRIMARY, [END])

    _, events = await stream(await make_client())

    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert events[-1] == "[DONE]"


# Before the first text: fallback still works


@pytest.mark.parametrize(
    "failure",
    [
        503,
        401,
        httpx.ConnectError,
        {"error": {"message": "not a stream"}},
        [httpx.ReadError],
        [{"error": {"code": 502, "message": "simulated"}}],
        [stream_chunk(PRIMARY, "", "stop", x_groq={"error": "simulated"})],
        [b"data: not json\n\n"],
        [],
        [{**END, "choices": [{"index": 0, "delta": {"reasoning": "Hmm"}}]}, httpx.ReadError],
    ],
    ids=[
        "503", "rejected key", "no connection", "json body", "dropped",
        "error event", "groq error", "bad json", "empty", "only reasoning",
    ],
)
async def test_failure_before_any_text_falls_back(
    stream, make_client, upstream, failure
):
    upstream.always(PRIMARY, failure)

    _, events = await stream(await make_client())

    assert text_in(events) == "Hello!"
    assert events[0]["model"] == BACKUP
    assert events[-1] == "[DONE]"


async def test_temporary_failures_are_retried(stream, make_client, upstream):
    upstream.queue(PRIMARY, 503, 503)

    _, events = await stream(await make_client())

    assert events[0]["model"] == PRIMARY
    assert upstream.models_called == [PRIMARY] * 3


async def test_silent_model_falls_back(stream, make_client, model_router, upstream):
    model_router.total_timeout = 0.6
    upstream.always(PRIMARY, [never()])

    _, events = await stream(await make_client())

    assert events[0]["model"] == BACKUP
    assert upstream.streams_closed == 2


async def test_silent_model_is_not_given_its_whole_share_of_the_time(
    stream, make_client, model_router, upstream
):
    model_router.first_text_timeout = 0.05
    upstream.always(PRIMARY, [never()])

    async with asyncio.timeout(3):  # Its share of the 60 seconds would be 20.
        _, events = await stream(await make_client())

    assert events[0]["model"] == BACKUP
    assert upstream.models_called == [PRIMARY, BACKUP]


async def test_silent_last_model_is_tried_again(
    stream, make_client, model_router, upstream, caplog, monkeypatch
):
    monkeypatch.setattr(main.logger, "propagate", True)
    monkeypatch.setattr(model_router, "first_text_timeout", 0.05)
    thinking = stream_chunk("slow-model", "")
    thinking["choices"][0]["delta"]["reasoning"] = "Hmm"
    upstream.queue(OPENROUTER, [never()], [thinking, never()])

    def retries():
        return REGISTRY.get_sample_value(
            "gateway_provider_retries_total",
            {"provider": "openrouter", "model": OPENROUTER},
        ) or 0

    before = retries()
    _, events = await stream(await make_client(), model="openrouter-free")

    assert text_in(events) == "Hello!"
    assert upstream.models_called == [OPENROUTER] * 3
    assert upstream.streams_closed == 3
    assert retries() - before == 2

    # pytest can capture the same line twice, so repeats are dropped.
    silent, reasoning = dict.fromkeys(
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("model timed out")
    )
    assert "sent=nothing" in silent and "chosen_model" not in silent
    assert "chosen_model=slow-model sent=reasoning" in reasoning


async def test_last_try_gets_all_the_remaining_time(
    stream, make_client, model_router, upstream
):
    model_router.first_text_timeout = 0.05
    ready = asyncio.Event()
    upstream.queue(OPENROUTER, [never()], [never()], [ready, "Slow", END])
    asyncio.get_running_loop().call_later(0.5, ready.set)

    _, events = await stream(await make_client(), model="openrouter-free")

    assert text_in(events) == "Slow"


async def test_silence_from_every_model_ends_with_a_timeout(
    chat, make_client, model_router, upstream
):
    model_router.total_timeout = 0.5
    model_router.first_text_timeout = 0.05
    upstream.always(OPENROUTER, [never()])

    response = await chat(await make_client(), model="openrouter-free", stream=True)

    assert response.status_code == 504
    assert upstream.models_called == [OPENROUTER] * 3


async def test_failure_of_every_model_is_a_normal_http_error(
    chat, make_client, upstream, redis_client
):
    client = await make_client()
    for model in (PRIMARY, BACKUP, OPENROUTER):
        upstream.always(model, 503)

    response = await chat(client, stream=True)

    assert response.status_code == 502
    assert "detail" in response.json()
    assert not await redis_client.exists(f"quota-lock:{client.id}")


async def test_bad_request_and_unknown_model_are_normal_errors(
    chat, make_client, upstream
):
    client = await make_client()
    upstream.queue(PRIMARY, 400)

    assert (await chat(client, stream=True)).status_code == 502
    assert (await chat(client, stream=True, model="nope")).status_code == 400
    assert upstream.models_called == [PRIMARY]


# After the first text: no switching models


@pytest.mark.parametrize(
    "failure",
    [
        [httpx.ReadError],
        [{"error": {"code": 502, "message": "simulated"}}],
        [],
        [asyncio.Event()],
    ],
    ids=["dropped", "error event", "ended early", "silent"],
)
async def test_failure_halfway_ends_with_an_error(
    stream, make_client, model_router, upstream, usage_records, redis_client, failure
):
    client = await make_client()
    model_router.stream_limits.idle = 0.1
    upstream.queue(PRIMARY, ["x" * 40, *failure])

    _, events = await stream(client, content="y" * 8)

    assert text_in(events) == "x" * 40
    assert events[-1]["error"]["code"] == 502
    assert "[DONE]" not in events
    assert upstream.models_called == [PRIMARY]
    assert upstream.streams_closed == 1

    # Usage is estimated at four bytes per token.
    [record] = await usage_records()
    assert (record.prompt_tokens, record.completion_tokens) == (2, 10)

    assert not await redis_client.exists(f"quota-lock:{client.id}")
    response, _ = await stream(client, content="y" * 8)
    assert response.headers["X-Cache-Status"] == "MISS"


async def test_long_answers_are_not_cut_off(stream, make_client, model_router, upstream):
    model_router.total_timeout = 0.3
    model_router.stream_limits.idle = 0.3
    gates = [asyncio.Event() for _ in range(5)]
    upstream.queue(PRIMARY, ["a", *(p for g in gates for p in (g, "a")), END])
    loop = asyncio.get_running_loop()
    for number, gate in enumerate(gates, start=1):
        loop.call_later(0.1 * number, gate.set)

    _, events = await stream(await make_client())

    assert text_in(events) == "aaaaaa"
    assert events[-1] == "[DONE]"


async def test_total_length_is_capped(stream, make_client, model_router, upstream):
    model_router.stream_limits.total = 0.1
    upstream.queue(PRIMARY, ["a", never()])

    async with asyncio.timeout(2):
        _, events = await stream(await make_client())

    assert "error" in events[-1]


@pytest.mark.parametrize("ending", [[httpx.ReadError], [asyncio.Event()], []])
async def test_missing_usage_does_not_spoil_a_complete_answer(
    stream, make_client, model_router, upstream, usage_records, ending
):
    client = await make_client()
    model_router.stream_limits.usage = 0.05
    upstream.queue(PRIMARY, ["x" * 40, stream_chunk(PRIMARY, "", "length"), *ending])

    _, events = await stream(client, stream_options={"include_usage": True})

    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert events[-1] == "[DONE]"
    [record] = await usage_records()
    assert record.completion_tokens == 10
    response, _ = await stream(client)
    assert response.headers["X-Cache-Status"] == "HIT"


async def test_hidden_reasoning_counts_towards_an_estimate(
    stream, make_client, upstream, usage_records
):
    thinking = {**END, "usage": None}
    thinking["choices"] = [{"index": 0, "delta": {"reasoning": "z" * 40}}]
    upstream.queue(PRIMARY, [thinking, "x" * 40, httpx.ReadError])

    _, events = await stream(await make_client())

    assert "z" not in json.dumps(events[:-1])
    [record] = await usage_records()
    assert record.completion_tokens == 20


# Circuit breaker


async def test_streams_that_keep_breaking_open_the_breaker(
    stream, make_client, upstream
):
    client = await make_client()
    upstream.always(PRIMARY, ["a", httpx.ReadError])
    for number in range(3):
        await stream(client, f"question {number}")
    upstream.requests.clear()

    _, events = await stream(client, "question 4")

    assert upstream.models_called == [OPENROUTER]
    assert events[-1] == "[DONE]"


async def test_completed_stream_closes_the_breaker(
    stream, make_client, model_router, upstream, monkeypatch
):
    now = 1000.0
    monkeypatch.setattr(circuit_breaker, "monotonic", lambda: now)
    breaker = model_router.circuit_breakers["groq"]
    for _ in range(3):
        await breaker.record_failure()
    now += 15

    await stream(await make_client())

    assert breaker.state == "closed"


# Cache and quota


@pytest.mark.parametrize("first, second", [(True, True), (True, False), (False, True)])
async def test_cache_is_shared_between_streamed_and_normal_requests(
    chat, make_client, upstream, first, second
):
    client = await make_client()
    await chat(client, stream=first)

    response = await chat(client, stream=second, stream_options={"include_usage": True})

    assert response.headers["X-Cache-Status"] == "HIT"
    assert len(upstream.requests) == 1
    if second:
        events = events_in(response.text)
        assert text_in(events) == "Hello!"
        assert events[-3]["choices"][0]["finish_reason"] == "stop"
        assert events[-2]["usage"] == USAGE
        assert events[-1] == "[DONE]"
    else:
        assert response.json()["choices"][0]["message"]["content"] == "Hello!"
        assert response.json()["usage"] == USAGE


async def test_streams_count_towards_the_quota(chat, make_client, upstream):
    client = await make_client(monthly_token_limit=10)

    first = await chat(client, "one", stream=True)
    second = await chat(client, "two", stream=True)

    assert first.status_code == 200
    assert second.status_code == 429
    assert len(upstream.requests) == 1


async def test_failed_usage_write_does_not_break_the_stream(
    stream, make_client, database, redis_client, monkeypatch
):
    client = await make_client()
    sessions = 0

    def broken_after_quota_check():
        nonlocal sessions
        sessions += 1
        if sessions > 1:
            raise ConnectionRefusedError("simulated outage")
        return database()

    monkeypatch.setattr(main, "SessionLocal", broken_after_quota_check)

    _, events = await stream(client)

    assert events[-1] == "[DONE]"
    assert not await redis_client.exists(f"quota-lock:{client.id}")


async def test_lock_is_renewed_during_long_answers(redis_client, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(quota_lock, "monotonic", lambda: now)

    async with client_quota_lock(redis_client, 1) as lock:
        await redis_client.expire("quota-lock:1", 100)
        await lock.renew()
        assert await redis_client.ttl("quota-lock:1") <= 100
        now += 61
        await lock.renew()
        assert await redis_client.ttl("quota-lock:1") > 200

        await redis_client.delete("quota-lock:1")
        now += 61
        await lock.renew()  # A lost lock must not break the answer.


async def test_stream_renews_its_lock(stream, make_client, monkeypatch):
    renewals = 0

    async def renew(self):
        nonlocal renewals
        renewals += 1

    monkeypatch.setattr(quota_lock.QuotaLock, "renew", renew)

    await stream(await make_client())

    assert renewals == 2


# Real server


def live_request(live_api, client):
    return live_api.stream(
        "POST",
        "/v1/chat/completions",
        headers=client.headers,
        json={
            "model": "balanced",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )


async def test_text_arrives_while_the_model_is_still_writing(
    live_api, make_client, upstream, redis_client
):
    client = await make_client()
    gate = asyncio.Event()
    upstream.queue(PRIMARY, ["first", gate, "second", END])

    async with asyncio.timeout(5), live_request(live_api, client) as response:
        received = response.aiter_text()
        text = await anext(received)
        assert "first" in text and "second" not in text
        assert await redis_client.exists(f"quota-lock:{client.id}")

        gate.set()
        async for more in received:
            text += more

    assert text_in(events_in(text)) == "firstsecond"
    # The lock is already free when the caller sees the end of the answer.
    assert not await redis_client.exists(f"quota-lock:{client.id}")


async def test_disconnect_stops_the_model_and_records_usage(
    live_api, make_client, model_router, upstream, redis_client, usage_records, summary
):
    client = await make_client()
    breaker = model_router.circuit_breakers["groq"]
    breaker.probe_in_flight = True
    upstream.queue(PRIMARY, ["x" * 40, never()])

    async with asyncio.timeout(5), live_request(live_api, client) as response:
        await anext(response.aiter_text())

    async def lock_is_free():
        return not await redis_client.exists(f"quota-lock:{client.id}")

    await eventually(lock_is_free)

    assert upstream.streams_closed == 1
    [record] = await usage_records()
    assert record.completion_tokens == 10
    assert not await redis_client.keys("llm-gateway:chat-cache:*")
    assert (breaker.failure_count, breaker.probe_in_flight) == (0, False)

    await asyncio.sleep(0.05)
    fields = summary()
    assert "stream=disconnected" in fields and "usage=estimated" in fields


async def test_disconnect_while_saving_does_not_lose_usage(
    live_api, make_client, upstream, redis_client, usage_records, monkeypatch
):
    client = await make_client()
    saving = asyncio.Event()
    record_usage = main.record_usage

    async def slow_record_usage(*args):
        saving.set()
        await asyncio.sleep(0.2)
        await record_usage(*args)

    monkeypatch.setattr(main, "record_usage", slow_record_usage)

    async with asyncio.timeout(5), live_request(live_api, client) as response:
        await anext(response.aiter_text())
        await saving.wait()

    async def lock_is_free():
        return not await redis_client.exists(f"quota-lock:{client.id}")

    await eventually(lock_is_free)
    [record] = await usage_records()
    assert record.total_tokens == 10


# Logs and metrics


async def test_stream_is_logged_and_counted(stream, make_client, upstream, summary):
    def counts():
        labels = {"provider": "groq"}
        return [
            REGISTRY.get_sample_value(name, {**labels, **extra}) or 0
            for name, extra in [
                ("gateway_streams_total", {"outcome": "completed"}),
                ("gateway_streams_total", {"outcome": "failed"}),
                ("gateway_stream_first_text_seconds_count", {}),
            ]
        ]

    client = await make_client()
    before = counts()

    await stream(client, "one")
    fields = summary()
    for field in (
        "status_code=200", "cache=miss", "provider=groq", f"model={PRIMARY}",
        "attempts=1", "fallback=false", "stream=completed", "usage=reported",
    ):
        assert field in fields
    assert any(field.startswith("first_text_ms=") for field in fields)

    upstream.queue(PRIMARY, ["a", httpx.ReadError])
    await stream(client, "two")
    assert "stream=failed" in summary()

    assert [a - b for a, b in zip(counts(), before)] == [1, 1, 2]


async def test_summary_covers_the_whole_stream(
    stream, make_client, upstream, summary
):
    gate = asyncio.Event()
    asyncio.get_running_loop().call_later(0.2, gate.set)
    upstream.queue(PRIMARY, ["a", gate, END])

    await stream(await make_client())

    durations = dict(f.split("=", 1) for f in summary() if "_ms=" in f)
    assert float(durations["duration_ms"]) >= 200
    assert float(durations["first_text_ms"]) < 200
