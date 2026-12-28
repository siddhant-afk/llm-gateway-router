import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import HTTPException
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def client_quota_lock(
        redis_client : redis.Redis,
        client_id : int
) -> AsyncIterator[None]:
    """Let each client make one model call at a time, so that concurrent
    requests can't all pass the quota check before any usage is recorded."""
    lock = redis_client.lock(
        f"quota-lock:{client_id}",
        timeout=300
    )

    try:
        acquired = await lock.acquire(blocking = True, blocking_timeout = 30)
    except RedisError as exc:
        # Don't call a provider if we cannot protect the quota.
        raise HTTPException(
            status_code=503,
            detail="Quota checking is temporarily unavailable."
        ) from exc

    if not acquired:
        raise HTTPException(
            status_code=429,
            detail="Another request for this client is in progress. Try again."
        )

    try:
        yield
    finally:
        try:
            await lock.release()
        except RedisError:
            # The work is done, and the lock expires by itself.
            logger.warning("Could not release the quota lock for client %s.", client_id)
