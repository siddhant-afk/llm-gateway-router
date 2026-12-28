"""Lets people try a public demo without a key, within strict limits.

Visitors share the owner's provider quotas, so there are limits per address and
for everyone together. Provider limits reset daily, and so do these.
"""

import hashlib
import secrets
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network

from fastapi import HTTPException, Request
from redis.exceptions import RedisError
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from config import CLIENT_IP_HEADER
from database import SessionLocal
from db_models import APIClient, DemoUsage
from rate_limiter import RedisFixedWindowRateLimiter
from schemas import ChatRequest

# Marks the clients these limits apply to. A visitor can't change it.
VISITOR_NAME = "demo-visitor"

HOUR = 60 * 60
DAY = 24 * HOUR

KEYS_PER_HOUR = 10  # Per address, as are the prompts below.
PROMPTS_PER_DAY = 20

# For everyone together, per UTC day. Groq's free plan allows 100 requests a day
# for each model. OpenRouter's allows 50, and an outage can use three of them.
DAILY_CAPS = {"visitor": 200, "prompt": 80, "outage": 15}

MAX_MESSAGES = 10
MAX_PROMPT_CHARACTERS = 1000
MAX_ANSWER_TOKENS = 1500  # Includes the model's hidden reasoning.


def is_visitor(client: APIClient) -> bool:
    return client.name == VISITOR_NAME


def _address(request: Request) -> str:
    """Who to count a request against. Without a usable address, callers share
    one allowance, so a wrong setting makes the limits stricter, not looser."""
    if CLIENT_IP_HEADER:
        value = request.headers.get(CLIENT_IP_HEADER, "")
    else:
        value = request.client.host if request.client else ""

    try:
        address = ip_address(value.strip())
    except ValueError:
        return "unknown"

    address = getattr(address, "ipv4_mapped", None) or address

    # One home connection usually has a whole /64 of IPv6 addresses.
    if address.version == 6:
        return str(ip_network((address.packed, 64), strict=False))

    return str(address)


async def _limit_address(
    request: Request, kind: str, limit: int, window_seconds: int, message: str
) -> None:
    limiter = RedisFixedWindowRateLimiter(
        request.app.state.redis, limit, window_seconds
    )

    try:
        allowed, retry_after = await limiter.allow(f"demo-{kind}:{_address(request)}")
    except RedisError as exc:
        raise HTTPException(
            status_code=503,
            detail="Rate limiting is temporarily unavailable.",
        ) from exc

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=message,
            headers={"Retry-After": str(max(1, retry_after))},
        )


async def _reserve(kind: str, message: str) -> None:
    """Count one use towards today's cap. This is kept in the database, because
    the counts in Redis may be lost when it restarts."""
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    add_one = (
        update(DemoUsage)
        .where(
            DemoUsage.day == today,
            DemoUsage.kind == kind,
            DemoUsage.count < DAILY_CAPS[kind],
        )
        .values(count=DemoUsage.count + 1)
    )

    async with SessionLocal() as session:
        reserved = (await session.execute(add_one)).rowcount

        if not reserved:
            session.add(DemoUsage(day=today, kind=kind, count=1))
            try:
                await session.flush()
                reserved = 1
            except IntegrityError:
                await session.rollback()  # The row exists, so the cap is used up.

        await session.commit()

    if not reserved:
        seconds_today = now.hour * HOUR + now.minute * 60 + now.second
        raise HTTPException(
            status_code=429,
            detail=message,
            headers={"Retry-After": str(DAY - seconds_today)},
        )


async def create_visitor(request: Request) -> str:
    """Create a client for one visitor, and return its key."""
    await _limit_address(
        request, "keys", KEYS_PER_HOUR, HOUR,
        "Too many demo sessions were started from your network.",
    )
    await _reserve("visitor", "The demo has reached its visitor limit for today.")

    key = f"gw_{secrets.token_urlsafe(32)}"

    async with SessionLocal() as session:
        session.add(
            APIClient(
                name=VISITOR_NAME,
                key_hash=hashlib.sha256(key.encode()).hexdigest(),
                monthly_token_limit=50_000,
                requests_per_minute=30,  # The page makes two for each prompt.
            )
        )
        await session.commit()

    return key


def restrict(body: ChatRequest) -> ChatRequest:
    """Keep a visitor's request small, and on the route whose use is counted."""
    if body.model != "balanced":
        raise HTTPException(400, "The demo only offers the balanced model.")

    if len(body.messages) > MAX_MESSAGES:
        raise HTTPException(400, f"The demo allows {MAX_MESSAGES} messages at most.")

    if sum(len(message.content) for message in body.messages) > MAX_PROMPT_CHARACTERS:
        raise HTTPException(
            400, f"Demo prompts can have {MAX_PROMPT_CHARACTERS} characters at most."
        )

    return body.model_copy(update={
        "max_completion_tokens": min(
            body.max_completion_tokens or MAX_ANSWER_TOKENS, MAX_ANSWER_TOKENS
        )
    })


async def count_prompt(request: Request, outage: bool) -> None:
    """Call this before a visitor's request goes to a model."""
    await _limit_address(
        request, "prompts", PROMPTS_PER_DAY, DAY,
        f"The demo allows {PROMPTS_PER_DAY} new prompts a day from one network.",
    )

    if outage:
        await _reserve(
            "outage",
            "Today's simulated outages are used up. Prompts without one may "
            "still work.",
        )
    else:
        await _reserve("prompt", "The demo has reached its prompt limit for today.")
