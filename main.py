from fastapi import FastAPI,HTTPException,Request, Depends, Response
from fastapi.responses import JSONResponse
import uvicorn
from time import perf_counter
from uuid import uuid4
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from schemas import ChatRequest,ChatCompletionResponse, UsageSummary, ModelInfo, ModelListResponse
from contextlib import asynccontextmanager
import httpx
from providers.base import InvalidProviderResponseError
from router import ModelRouter, UnknownModelError
from rate_limiter import enforce_rate_limit, RedisFixedWindowRateLimiter
import redis.asyncio as redis
from redis.exceptions import RedisError
from config import REDIS_URL, ConfigError, validate_settings
from cache import RedisResponseCache
from auth import require_gateway_key
from database import DATABASE_ERRORS, SessionLocal
from db_models import UsageRecord, APIClient
from sqlalchemy import func, select
from datetime import datetime, timezone
from quota_lock import client_quota_lock
from circuit_breaker import CircuitOpenError
from telemetry import CACHE_LOOKUPS, current_trace, logger, record_http_request, start_trace

async def check_connections(redis_client : redis.Redis) -> None:
    """Stop at startup if Redis or the database isn't ready to use."""
    try:
        await redis_client.ping()
    except RedisError as exc:
        raise ConfigError(
            f"Can't connect to Redis ({type(exc).__name__}). "
            "Check that it is running and that REDIS_URL is correct."
        ) from None

    try:
        async with SessionLocal() as session:
            # Naming every column also catches migrations that haven't been run.
            await session.execute(select(APIClient).limit(1))
            await session.execute(select(UsageRecord).limit(1))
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
    )

    redis_client = redis.from_url(
        REDIS_URL,
        decode_responses = True,
    )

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

@app.middleware("http")
async def track_request(request : Request, call_next):
    trace = start_trace(uuid4().hex)
    request.state.request_id = trace.request_id
    started_at = perf_counter()

    def record(status : int, error : Exception | None = None) -> None:
        path = request.url.path
        route_path = getattr(request.scope.get("route"), "path", None)

        # FastAPI's own pages, such as /docs, don't set a route on the request.
        if route_path is None and path in {app.docs_url, app.redoc_url, app.openapi_url}:
            route_path = path

        record_http_request(
            trace,
            request.method,
            path,
            route_path,
            status,
            perf_counter() - started_at,
            error
        )

    try:
        response = await call_next(request)
    except Exception as exc:
        record(500, exc)
        raise

    response.headers["X-Request-ID"] = trace.request_id
    record(response.status_code)

    return response

@app.get("/health")
def health():
    """Return a small response so we can tell whether the API is running."""
    return {"status" : "ok"}


@app.get("/metrics")
def metrics() -> Response:
    """Totals for Prometheus. Like /health, this needs no key, so it must not
    include anything about individual clients."""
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

    cache = http_request.app.state.response_cache
    cached_response = await cache.get(gateway_client.id,body)

    if cached_response is None:
        async with client_quota_lock(http_request.app.state.redis, gateway_client.id):
            # An identical request may have finished while we waited for the lock.
            cached_response = await cache.get(gateway_client.id,body)

            if cached_response is None:
                http_response.headers["X-Cache-Status"] = "MISS"
                trace.cache = "miss"
                CACHE_LOOKUPS.labels("miss").inc()
                return await complete_and_record(http_request, body, gateway_client)

    http_response.headers["X-Cache-Status"] = "HIT"
    trace.cache = "hit"
    trace.model = cached_response.model
    CACHE_LOOKUPS.labels("hit").inc()
    return cached_response


async def complete_and_record(http_request : Request,
                              body : ChatRequest,
                              gateway_client : APIClient) -> ChatCompletionResponse:
    """Check the quota, call a model, then record usage and cache the answer."""

    router = http_request.app.state.router
    cache = http_request.app.state.response_cache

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

    try:
        result = await router.complete(body)

        if result.usage is not None:
            try:
                async with SessionLocal() as session:
                    usage_record = UsageRecord(
                        model = result.model,
                        prompt_tokens = result.usage.prompt_tokens,
                        completion_tokens = result.usage.completion_tokens,
                        total_tokens = result.usage.total_tokens,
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
                    http_request.state.request_id,
                    gateway_client.id,
                    result.model,
                    result.usage.prompt_tokens,
                    result.usage.completion_tokens
                )
        await cache.set(gateway_client.id,body,result)
        return result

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