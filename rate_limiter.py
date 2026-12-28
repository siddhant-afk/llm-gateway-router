from math import ceil
from time import monotonic

import redis.asyncio as redis
from redis.exceptions import RedisError

from fastapi import HTTPException,Request, Depends
from auth import require_gateway_key
from db_models import APIClient


FIXED_WINDOW_SCRIPT = """
local count = redis.call("INCR", KEYS[1])

if count == 1 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
end

local retry_after = redis.call("TTL", KEYS[1])

if count > tonumber(ARGV[2]) then
    return {0, retry_after}
end

return {1,0}
"""


class RedisFixedWindowRateLimiter:
    def __init__(
            self,
            client : redis.Redis,
            limit : int,
            window_seconds : int):
        self.client = client
        self.limit = limit
        self.window_seconds = window_seconds

    async def allow(self,client_key : str, limit : int | None = None) -> tuple[bool,int]:

        request_limit = self.limit if limit is None else limit

        redis_key = f"llm-gateway:rate-limit:{client_key}"

        allowed, retry_after = await self.client.eval(
            FIXED_WINDOW_SCRIPT,
            1,
            redis_key,
            self.window_seconds,
            request_limit
        )

        return bool(allowed), int(retry_after)


# class FixedWindowRateLimiter:
#     def __init__(self,limit: int,window_seconds:int):
#         if limit <= 0 or window_seconds <= 0:
#             raise ValueError("Limit and window must be positive.")

#         self.limit = limit
#         self.window_seconds = window_seconds
#         self.windows : dict[str,tuple[float,int]] = {}

#     def allow(self,key : str) -> tuple[bool,int]:
#         now = monotonic()
#         start, count = self.windows.get(key,(now,0))

#         if now - start >= self.window_seconds:
#             start,count = now,0

#         if count >= self.limit:
#             seconds_left = ceil(self.window_seconds - (now - start))
#             return False, max(1, seconds_left)

#         self.windows[key] = (start,count + 1)
#         return True, 0

# limiter = FixedWindowRateLimiter(limit = 5, window_seconds=60)

async def enforce_rate_limit(request :Request,
                             gateway_client : APIClient = Depends(require_gateway_key)) -> None:
                             
    client_key = f"api-client:{gateway_client.id}"

    limiter = request.app.state.rate_limiter

    try:
        allowed, retry_after = await limiter.allow(client_key, limit = gateway_client.requests_per_minute)
    except RedisError as exc:
        # Don't call a provider if we cannot check the limit.
        raise HTTPException(
            status_code=503,
            detail="Rate limiting is temporarily unavailable."
        ) from exc

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Request limit exceeded. Try again later.",
            headers={"Retry-After" : str(max(1,retry_after))}
        )
    
        