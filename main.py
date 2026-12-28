import asyncio
import secrets
from time import monotonic
from fastapi import FastAPI,HTTPException,Request, Depends, Response
from fastapi.responses import JSONResponse
import uvicorn
from collections.abc import Iterator
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from schemas import ChatRequest,ChatCompletionResponse, ChatUsage, UsageSummary, ModelInfo, ModelListResponse
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
import httpx
from providers.base import InvalidProviderResponseError
from router import ModelRouter, UnknownModelError
from rate_limiter import enforce_rate_limit, RedisFixedWindowRateLimiter
import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff
from redis.exceptions import AuthenticationError, ConnectionError as RedisConnectionError, RedisError, TimeoutError as RedisTimeoutError
import demo
from config import DEMO_MODE, METRICS_TOKEN, PUBLIC_DEMO, REDIS_URL, ConfigError, validate_settings
from cache import RedisResponseCache
from auth import require_gateway_key
from database import DATABASE_ERRORS, SessionLocal
from db_models import UsageRecord, APIClient, DemoUsage
from sqlalchemy import func, select
from datetime import datetime, timezone
from quota_lock import QuotaLock, client_quota_lock
from circuit_breaker import CircuitOpenError
import visitors
from streaming import ChatStreamResponse, cached_stream_response
from telemetry import (
    CACHE_LOOKUPS,
    TrackRequests,
    current_trace,
    logger,
    record_first_text,
    record_stream_end
)

REDIS_WAIT_SECONDS = 30


def connect_to_redis(url : str) -> redis.Redis:
    """Free hosts may put an idle Redis to sleep, so allow it time to wake up."""
    options = {
        "decode_responses" : True,
        "socket_connect_timeout" : 10,
        # Waits about 5 seconds in total. A timeout isn't retried, because the
        # command may have run: a lock taken twice would block its own client.
        "retry" : Retry(
            ExponentialBackoff(cap=2, base=0.25),
            retries=4,
            supported_errors=(RedisConnectionError,)
        )
    }

    if not url.startswith("unix:"):
        # Keep-alive packets would stop both services from ever going to sleep.
        options["socket_keepalive"] = False

    return redis.from_url(url, **options)


async def wait_for_redis(redis_client : redis.Redis) -> None:
    deadline = monotonic() + REDIS_WAIT_SECONDS
    warned = False

    while True:
        try:
            await redis_client.ping()
            return
        except RedisError as exc:
            may_recover = isinstance(
                exc, (RedisConnectionError, RedisTimeoutError)
            ) and not isinstance(exc, AuthenticationError)

            if not may_recover or monotonic() >= deadline:
                raise ConfigError(
                    f"Can't connect to Redis ({type(exc).__name__}). "
                    "Check that it is running and that REDIS_URL is correct."
                ) from None

            if not warned:
                logger.warning(
                    "Can't reach Redis yet (%s). Trying for up to %s seconds.",
                    type(exc).__name__,
                    REDIS_WAIT_SECONDS
                )
                warned = True

        await asyncio.sleep(0.5)


async def check_connections(redis_client : redis.Redis) -> None:
    """Stop at startup if Redis or the database isn't ready to use."""
    await wait_for_redis(redis_client)

    try:
        async with SessionLocal() as session:
            # Naming every column also catches migrations that haven't been run.
            await session.execute(select(APIClient).limit(1))
            await session.execute(select(UsageRecord).limit(1))

            if PUBLIC_DEMO:
                await session.execute(select(DemoUsage).limit(1))
    except DATABASE_ERRORS as exc:
        reason = getattr(exc, "orig", None) or type(exc).__name__
        raise ConfigError(
            f"Can't use the database ({reason}). "
            "Check DATABASE_URL, then run: alembic upgrade head"
        ) from None


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_settings()

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(30.0),
        event_hooks={"request" : [demo.fail_if_groq_is_down]} if DEMO_MODE else None,
    )

    redis_client = connect_to_redis(REDIS_URL)

    app.state.rate_limiter = RedisFixedWindowRateLimiter(
        redis_client,
        limit=5,
        window_seconds=60
    )

    app.state.http = http_client
    app.state.router = ModelRouter(http_client)
    app.state.redis = redis_client
    app.state.response_cache = RedisResponseCache(
        redis_client,
        ttl_seconds=300
    )

    try:
        await check_connections(redis_client)
        yield
    finally:
        await redis_client.aclose()
        await http_client.aclose()

app = FastAPI(
    title="LLM Gateway",
    description="An LLM Gateway Router with fallbacks,rate limiting,caching,etc.",
    lifespan=lifespan
)

async def database_error_handler(request : Request, exc : Exception) -> JSONResponse:
    logger.error(
        "database error request_id=%s path=%s",
        request.state.request_id,
        request.url.path,
        exc_info=exc
    )
    return JSONResponse(
        status_code=503,
        content={"detail" : "The database is temporarily unavailable."}
    )

for error_type in DATABASE_ERRORS:
    app.add_exception_handler(error_type, database_error_handler)

if DEMO_MODE:
    demo.install(app, public=PUBLIC_DEMO)

# Added last, so that it wraps everything else.
app.add_middleware(TrackRequests)

@app.get("/health")
def health():
    """Return a small response so we can tell whether the API is running."""
    return {"status" : "ok"}


@app.get("/metrics")
def metrics(request : Request) -> Response:
    """Totals for Prometheus. This may be open to anyone, so it must not include
    anything about individual clients."""
    if METRICS_TOKEN:
        sent = request.headers.get("Authorization", "")

        if not secrets.compare_digest(
            sent.encode(), f"Bearer {METRICS_TOKEN}".encode()
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid metrics token.",
                headers={"WWW-Authenticate" : "Bearer"}
            )
    elif PUBLIC_DEMO:
        raise HTTPException(
            status_code=404,
            detail="Metrics are off. Set METRICS_TOKEN to use them."
        )

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)



@app.post("/v1/chat/completions",
           response_model=ChatCompletionResponse,
           dependencies=[Depends(enforce_rate_limit)])
async def create_chat_completion(http_request: Request,
                           body : ChatRequest,
                           http_response : Response,
                           gateway_client : APIClient = Depends(require_gateway_key)):

    trace = current_trace()
    trace.client_id = gateway_client.id
    trace.route = body.model

    if visitors.is_visitor(gateway_client):
        body = visitors.restrict(body)

    include_usage = body.stream_options is not None and body.stream_options.include_usage
    cache = http_request.app.state.response_cache
    cached_response = await cache.get(gateway_client.id,body)

    if cached_response is None:
        async with AsyncExitStack() as held:
            lock = await held.enter_async_context(
                client_quota_lock(http_request.app.state.redis, gateway_client.id)
            )

            # An identical request may have finished while we waited for the lock.
            cached_response = await cache.get(gateway_client.id,body)

            if cached_response is None:
                http_response.headers["X-Cache-Status"] = "MISS"
                trace.cache = "miss"
                CACHE_LOOKUPS.labels("miss").inc()
                await check_token_quota(gateway_client)

                if visitors.is_visitor(gateway_client):
                    await visitors.count_prompt(http_request, demo.outage_requested())

                if not body.stream:
                    return await complete_and_record(http_request, body, gateway_client)

                return await stream_and_record(
                    http_request, body, gateway_client, include_usage, lock, held
                )

    http_response.headers["X-Cache-Status"] = "HIT"
    trace.cache = "hit"
    trace.model = cached_response.model
    CACHE_LOOKUPS.labels("hit").inc()

    if body.stream:
        return cached_stream_response(cached_response, include_usage)

    return cached_response


async def check_token_quota(gateway_client : APIClient) -> None:
    month_start = datetime.now(timezone.utc).replace(
        day = 1,
        hour = 0,
        minute= 0,
        second= 0,
        microsecond= 0
    )

    usage_statement = select(
        func.coalesce(func.sum(UsageRecord.total_tokens),0)
    ).where(
        UsageRecord.client_id == gateway_client.id,
        UsageRecord.created_at >= month_start
    )
    async with SessionLocal() as session:
        monthly_tokens = await session.scalar(usage_statement)

    if monthly_tokens >= gateway_client.monthly_token_limit:
        raise HTTPException(
            status_code=429,
            detail="Monthly token quota exceeded."
        )


async def record_usage(gateway_client : APIClient, model : str, usage : ChatUsage) -> None:
    try:
        async with SessionLocal() as session:
            usage_record = UsageRecord(
                model = model,
                prompt_tokens = usage.prompt_tokens,
                completion_tokens = usage.completion_tokens,
                total_tokens = usage.total_tokens,
                client_id = gateway_client.id
            )
            session.add(usage_record)
            await session.commit()
    except DATABASE_ERRORS:
        # The answer is already paid for, so return it. The log line
        # holds what is needed to correct the client's usage.
        logger.exception(
            "usage not recorded request_id=%s client_id=%s model=%s "
            "prompt_tokens=%s completion_tokens=%s",
            current_trace().request_id,
            gateway_client.id,
            model,
            usage.prompt_tokens,
            usage.completion_tokens
        )


@contextmanager
def provider_errors_as_http(body : ChatRequest) -> Iterator[None]:
    """Turn a failure to get an answer into the matching HTTP error."""
    try:
        yield

    except CircuitOpenError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model providers are temporarily unavailable. Try again shortly."
        ) from exc

    except UnknownModelError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown gateway model : {body.model}"
        ) from exc

    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="The model provider did not respond before the timeout."
        ) from exc

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="The request to the model provider failed.",
        ) from exc

    except InvalidProviderResponseError as exc:
        raise HTTPException(
            status_code=502,
            detail="The model provider returned an unexpected response."
        ) from exc


async def complete_and_record(http_request : Request,
                              body : ChatRequest,
                              gateway_client : APIClient) -> ChatCompletionResponse:
    """Call a model, then record usage and cache the answer."""

    with provider_errors_as_http(body):
        router = demo.router_for(http_request.app, gateway_client.id)
        result = await router.complete(body)

    if result.usage is not None:
        await record_usage(gateway_client, result.model, result.usage)

    await http_request.app.state.response_cache.set(gateway_client.id,body,result)
    return result


async def stream_and_record(http_request : Request,
                            body : ChatRequest,
                            gateway_client : APIClient,
                            include_usage : bool,
                            lock : QuotaLock,
                            held : AsyncExitStack) -> ChatStreamResponse:
    """Start streaming an answer. Usage is recorded, the answer cached and the
    lock released when the stream ends, whether or not it was completed."""

    with provider_errors_as_http(body):
        router = demo.router_for(http_request.app, gateway_client.id)
        stream = await router.stream(body)

    trace = current_trace()
    record_first_text(stream.provider)

    # The response outlives the endpoint, so it takes over the lock.
    held_by_response = held.pop_all()

    async def save() -> None:
        record_stream_end(stream.provider, stream.outcome)
        trace.usage = "estimated" if stream.usage is None else "reported"
        await record_usage(gateway_client, stream.model, stream.usage_or_estimate())

        if stream.outcome == "completed":
            await http_request.app.state.response_cache.set(
                gateway_client.id, body, stream.to_response()
            )

    async def finish() -> None:
        async with held_by_response:
            try:
                await stream.close()
            finally:
                await save()

    return ChatStreamResponse(
        stream, include_usage, on_text=lock.renew, on_finish=finish
    )


@app.get(
    "/v1/usage",
    response_model=UsageSummary,
    dependencies=[Depends(enforce_rate_limit)]
)
async def get_usage_summary(
    gateway_client : APIClient = Depends(require_gateway_key)
):

    month_start = datetime.now(timezone.utc).replace(
        day=1,
        hour=0,
        minute=0,
        second=0,
        microsecond=0
    )

    statement = select(
        func.count(UsageRecord.id),
        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
        func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
        func.coalesce(func.sum(UsageRecord.total_tokens),0)
    ).where(UsageRecord.client_id == gateway_client.id,
            UsageRecord.created_at >= month_start)

    async with SessionLocal() as session:
        result = await session.execute(statement)
        request_count, prompt_tokens, completion_tokens, total_tokens = result.one()

    return UsageSummary(
        request_count=request_count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        monthly_token_limit=gateway_client.monthly_token_limit,
        remaining_tokens=max(0, gateway_client.monthly_token_limit - total_tokens))


@app.get(
    "/v1/models",
    response_model=ModelListResponse,
    dependencies=[Depends(enforce_rate_limit)]
)
async def list_models(
    http_request: Request,
    gateway_client: APIClient = Depends(require_gateway_key)
) -> ModelListResponse:

    router = http_request.app.state.router

    return ModelListResponse(
        data = [
            ModelInfo(id = model_alias)
            for model_alias in router.routes
        ]
    )


if __name__ == "__main__":
    uvicorn.run("main:app",
                host="127.0.0.1", 
                port=8000, 
                reload=True)