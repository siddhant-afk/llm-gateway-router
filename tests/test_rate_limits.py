import asyncio

from rate_limiter import RedisFixedWindowRateLimiter


async def test_requests_over_the_limit_get_429(api, make_client):
    client = await make_client(requests_per_minute=2)

    responses = [
        await api.get("/v1/models", headers=client.headers) for _ in range(3)
    ]

    assert [r.status_code for r in responses] == [200, 200, 429]
    assert 1 <= int(responses[-1].headers["Retry-After"]) <= 60


async def test_each_client_has_its_own_limit(api, make_client):
    first = await make_client("first", requests_per_minute=1)
    second = await make_client("second", requests_per_minute=1)

    await api.get("/v1/models", headers=first.headers)
    blocked = await api.get("/v1/models", headers=first.headers)
    allowed = await api.get("/v1/models", headers=second.headers)

    assert blocked.status_code == 429
    assert allowed.status_code == 200


async def test_limit_resets_after_the_window(redis_client):
    limiter = RedisFixedWindowRateLimiter(redis_client, limit=1, window_seconds=1)

    assert (await limiter.allow("key"))[0] is True
    assert (await limiter.allow("key"))[0] is False
    await asyncio.sleep(1.1)
    assert (await limiter.allow("key"))[0] is True


async def test_redis_outage_returns_503(api, make_client, redis_server):
    client = await make_client()
    redis_server.connected = False

    response = await api.get("/v1/models", headers=client.headers)

    assert response.status_code == 503
