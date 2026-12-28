import pytest


async def test_health_needs_no_key(api):
    response = await api.get("/health")

    assert response.status_code == 200
    assert response.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "method, path",
    [("GET", "/v1/models"), ("GET", "/v1/usage"), ("POST", "/v1/chat/completions")],
)
@pytest.mark.parametrize("headers", [{}, {"X-Gateway-Key": "wrong"}])
async def test_missing_or_unknown_key_is_rejected(
    api, upstream, method, path, headers
):
    body = {"model": "balanced", "messages": [{"role": "user", "content": "Hi"}]}
    response = await api.request(
        method, path, headers=headers, json=body if method == "POST" else None
    )

    assert response.status_code == 401
    assert upstream.requests == []


async def test_inactive_client_is_rejected(api, make_client):
    client = await make_client(is_active=False)

    response = await api.get("/v1/models", headers=client.headers)

    assert response.status_code == 401


async def test_active_client_can_list_models(api, make_client):
    client = await make_client()

    response = await api.get("/v1/models", headers=client.headers)

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [
        "balanced",
        "openrouter-free",
    ]
