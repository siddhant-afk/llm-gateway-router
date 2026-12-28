import asyncio
from datetime import datetime, timedelta, timezone

from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError

import main
from db_models import UsageRecord


async def test_usage_is_recorded_and_reported(api, chat, make_client):
    client = await make_client(monthly_token_limit=100)
    await chat(client)

    usage = (await api.get("/v1/usage", headers=client.headers)).json()

    assert usage == {
        "request_count": 1,
        "prompt_tokens": 6,
        "completion_tokens": 4,
        "total_tokens": 10,
        "monthly_token_limit": 100,
        "remaining_tokens": 90,
    }


async def test_request_is_blocked_once_quota_is_used(chat, make_client, upstream):
    client = await make_client(monthly_token_limit=10)

    first = await chat(client, "one")
    second = await chat(client, "two")

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["detail"] == "Monthly token quota exceeded."
    assert len(upstream.requests) == 1


async def test_quota_is_per_client(chat, make_client):
    first = await make_client("first", monthly_token_limit=10)
    second = await make_client("second", monthly_token_limit=10)

    await chat(first, "one")

    assert (await chat(first, "two")).status_code == 429
    assert (await chat(second, "two")).status_code == 200


async def test_last_months_usage_does_not_count(chat, make_client, database):
    client = await make_client(monthly_token_limit=10)
    month_start = datetime.now(timezone.utc).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    async with database() as session:
        session.add(
            UsageRecord(
                model="old",
                prompt_tokens=500,
                completion_tokens=500,
                total_tokens=1000,
                client_id=client.id,
                created_at=month_start - timedelta(seconds=1),
            )
        )
        await session.commit()

    assert (await chat(client)).status_code == 200


async def test_concurrent_requests_cannot_both_spend_the_quota(
    chat, make_client, upstream
):
    client = await make_client(monthly_token_limit=10)
    upstream.delay = 0.05

    responses = await asyncio.gather(chat(client, "one"), chat(client, "two"))

    assert sorted(r.status_code for r in responses) == [200, 429]
    assert len(upstream.requests) == 1


async def test_expired_lock_does_not_lose_the_answer(
    chat, make_client, upstream, redis_client
):
    client = await make_client()
    upstream.delay = 0.1

    pending = asyncio.create_task(chat(client))
    while not upstream.requests:
        await asyncio.sleep(0.01)
    assert await redis_client.delete(f"quota-lock:{client.id}") == 1

    assert (await pending).status_code == 200


async def test_cached_answers_do_not_wait_for_the_lock(
    chat, make_client, upstream
):
    client = await make_client()
    await chat(client, "cached")
    upstream.delay = 0.5

    slow = asyncio.create_task(chat(client, "slow"))
    while len(upstream.requests) < 2:
        await asyncio.sleep(0.01)
    cached = await chat(client, "cached")

    assert cached.headers["X-Cache-Status"] == "HIT"
    assert not slow.done()
    assert (await slow).status_code == 200


async def test_identical_concurrent_requests_call_the_model_once(
    chat, make_client, upstream
):
    client = await make_client()
    upstream.delay = 0.05

    responses = await asyncio.gather(chat(client), chat(client))

    assert sorted(r.headers["X-Cache-Status"] for r in responses) == ["HIT", "MISS"]
    assert len(upstream.requests) == 1


async def test_quota_lock_redis_failure_returns_503(
    chat, make_client, redis_client, monkeypatch
):
    client = await make_client()

    class BrokenLock:
        async def acquire(self, **kwargs):
            raise RedisConnectionError("simulated outage")

    monkeypatch.setattr(redis_client, "lock", lambda *a, **k: BrokenLock())

    assert (await chat(client)).status_code == 503


async def test_answer_survives_a_failed_usage_write(
    chat, make_client, database, monkeypatch, caplog
):
    client = await make_client()

    def session_with_broken_commit():
        session = database()

        async def commit():
            raise OperationalError("INSERT", {}, Exception("disk full"))

        session.commit = commit
        return session

    monkeypatch.setattr(main, "SessionLocal", session_with_broken_commit)
    monkeypatch.setattr(main.logger, "propagate", True)

    assert (await chat(client)).status_code == 200
    assert "usage not recorded" in caplog.text
