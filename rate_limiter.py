from math import ceil
from time import monotonic

from fastapi import HTTPException,Request

class FixedWindowRateLimiter:
    def __init__(self,limit: int,window_seconds:int):
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("Limit and window must be positive.")

        self.limit = limit
        self.window_seconds = window_seconds
        self.windows : dict[str,tuple[float,int]] = {}

    def allow(self,key : str) -> tuple[bool,int]:
        now = monotonic()
        start, count = self.windows.get(key,(now,0))

        if now - start >= self.window_seconds:
            start,count = now,0

        if count >= self.limit:
            seconds_left = ceil(self.window_seconds - (now - start))
            return False, max(1, seconds_left)

        self.windows[key] = (start,count + 1)
        return True, 0

limiter = FixedWindowRateLimiter(limit = 5, window_seconds=60)

async def enforce_rate_limit(request :Request) -> None:
    client_key = (
        request.client.host
        if request.client is not None
        else "unknown"
    )

    allowed, retry_after = limiter.allow(client_key)

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Request limit exceeded. Try again later.",
            headers={"Retry-After" : str(retry_after)}
        )
    
        