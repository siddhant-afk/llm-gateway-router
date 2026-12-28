from collections.abc import AsyncIterator

from fastapi import Depends, HTTPException, Request

from auth import require_gateway_key
from db_models import APIClient

async def enforce_client_quota_lock(
        request : Request,
        gateway_client : APIClient = Depends(require_gateway_key)
) -> AsyncIterator[None]:
    lock =request.app.state.redis.lock(
        f"quota-lock:{gateway_client.id}",
        timeout=300
    )

    acquired = await lock.acquire(blocking = True, blocking_timeout = 30)

    if not acquired:
        raise HTTPException(
            status_code=429,
            detail="Another request for this client is in progress. Try again."
        )

    try:
        yield
    finally:
        await lock.release()