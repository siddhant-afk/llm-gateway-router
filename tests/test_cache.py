from cache import RedisResponseCache
from schemas import ChatCompletionResponse, ChatRequest


async def test_repeat_request_is_served_from_cache(
    api, chat, make_client, upstream
):
    client = await make_client()

    first = await chat(client)
    second = await chat(client)

    assert first.headers["X-Cache-Status"] == "MISS"
    assert second.headers["X-Cache-Status"] == "HIT"
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["id"] != first.json()["id"]
    assert len(upstream.requests) == 1

    usage = await api.get("/v1/usage", headers=client.headers)
    assert usage.json()["request_count"] == 1


async def test_different_parameters_miss_the_cache(chat, make_client, upstream):
    client = await make_client()

    await chat(client, temperature=0.1)
    response = await chat(client, temperature=0.2)

    assert response.headers["X-Cache-Status"] == "MISS"
    assert len(upstream.requests) == 2


async def test_cache_is_not_shared_between_clients(chat, make_client):
    first = await make_client("first")
    second = await make_client("second")

    await chat(first)
    response = await chat(second)

    assert response.headers["X-Cache-Status"] == "MISS"


async def test_cached_answers_expire(chat, make_client, redis_client):
    client = await make_client()
    await chat(client)

    [key] = await redis_client.keys("llm-gateway:chat-cache:*")

    assert 0 < await redis_client.ttl(key) <= 300


async def test_failures_are_not_cached(chat, make_client, upstream):
    client = await make_client()
    upstream.queue("groq-primary", 400)

    assert (await chat(client)).status_code == 502
    assert (await chat(client)).status_code == 200


async def test_redis_outage_is_treated_as_a_miss(redis_client, redis_server):
    cache = RedisResponseCache(redis_client)
    request = ChatRequest(
        model="balanced", messages=[{"role": "user", "content": "Hi"}]
    )
    response = ChatCompletionResponse(
        id="id",
        created=1,
        model="model",
        choices=[{"index": 0, "message": {"content": "Hello!"}}],
    )
    redis_server.connected = False

    await cache.set(1, request, response)

    assert await cache.get(1, request) is None
