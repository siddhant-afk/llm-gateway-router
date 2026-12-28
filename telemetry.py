"""Request logs and Prometheus metrics.

Labels only ever hold values we choose (routes, configured models, statuses),
never text from callers, so the number of time series stays small.
"""

import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from prometheus_client import Counter, Histogram
from starlette.datastructures import MutableHeaders

logger = logging.getLogger("llm_gateway.requests")
logger.setLevel(logging.INFO)
logger.propagate = False

handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
logger.addHandler(handler)

DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 90)

HTTP_REQUESTS = Counter(
    "gateway_http_requests_total",
    "HTTP requests handled",
    ["method", "path", "status"],
)
HTTP_DURATION = Histogram(
    "gateway_http_request_duration_seconds",
    "Time to handle an HTTP request",
    ["path"],
    buckets=DURATION_BUCKETS,
)
CACHE_LOOKUPS = Counter(
    "gateway_cache_lookups_total",
    "Chat requests by cache result",
    ["result"],
)
PROVIDER_ATTEMPTS = Counter(
    "gateway_provider_attempts_total",
    "Calls made to providers, including retries",
    ["provider", "model", "outcome"],
)
PROVIDER_DURATION = Histogram(
    "gateway_provider_attempt_duration_seconds",
    "Time taken by one call to a provider",
    ["provider", "model"],
    buckets=DURATION_BUCKETS,
)
PROVIDER_RETRIES = Counter(
    "gateway_provider_retries_total",
    "Calls that repeated a failed call to the same model",
    ["provider", "model"],
)
PROVIDER_SKIPS = Counter(
    "gateway_provider_skips_total",
    "Times a provider was skipped because its circuit breaker was open",
    ["provider"],
)
FALLBACKS = Counter(
    "gateway_fallbacks_total",
    "Chat requests answered by a model other than the route's first choice",
    ["route", "provider"],
)
STREAMS = Counter(
    "gateway_streams_total",
    "Streamed answers from providers by how they ended",
    ["provider", "outcome"],
)
FIRST_TEXT = Histogram(
    "gateway_stream_first_text_seconds",
    "Time from receiving a request to having the first text of its answer",
    ["provider"],
    buckets=DURATION_BUCKETS,
)


@dataclass
class RequestTrace:
    """What happened while handling one HTTP request."""

    request_id: str | None = None
    client_id: int | None = None
    route: str | None = None
    cache: str | None = None
    provider: str | None = None
    model: str | None = None
    attempts: int | None = None
    fallback: bool | None = None
    stream: str | None = None
    first_text_ms: str | None = None
    usage: str | None = None
    # Every provider call and skip, in order.
    steps: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=perf_counter)


_current_trace: ContextVar[RequestTrace | None] = ContextVar("trace", default=None)


def start_trace(request_id: str) -> RequestTrace:
    trace = RequestTrace(request_id=request_id)
    _current_trace.set(trace)
    return trace


def current_trace() -> RequestTrace:
    """The trace for this request, or a throwaway one outside a request."""
    return _current_trace.get() or RequestTrace()


def _format(value: object) -> str:
    text = str(value).lower() if isinstance(value, bool) else str(value)
    # Quote anything unusual, so no value can fake another field or log line.
    return text if re.fullmatch(r"[\w.:/@+-]+", text, re.ASCII) else json.dumps(text)


def log_event(level: int, event: str, exc_info=None, **fields: object) -> None:
    """Log `event key=value ...`, leaving out fields that are None."""
    details = " ".join(
        f"{name}={_format(value)}"
        for name, value in fields.items()
        if value is not None
    )
    logger.log(level, "%s %s", event, details, exc_info=exc_info)


@dataclass
class Attempt:
    outcome: str = "unknown"


@contextmanager
def provider_attempt(provider: str, model: str, number: int) -> Iterator[Attempt]:
    """Time and record one call to a provider. The caller sets the outcome,
    unless the call raises."""
    trace = current_trace()
    trace.attempts = (trace.attempts or 0) + 1
    attempt = Attempt()
    started_at = perf_counter()

    try:
        yield attempt
    except BaseException as exc:
        # CancelledError here usually means the model used up its time limit.
        attempt.outcome = type(exc).__name__
        raise
    finally:
        elapsed = perf_counter() - started_at
        PROVIDER_ATTEMPTS.labels(provider, model, attempt.outcome).inc()
        PROVIDER_DURATION.labels(provider, model).observe(elapsed)

        if number > 1:
            PROVIDER_RETRIES.labels(provider, model).inc()

        trace.steps.append({
            "provider": provider,
            "model": model,
            "outcome": attempt.outcome,
            "duration_ms": round(elapsed * 1000),
        })
        log_event(
            logging.INFO if attempt.outcome == "200" else logging.WARNING,
            "provider attempt",
            request_id=trace.request_id,
            provider=provider,
            model=model,
            attempt=number,
            outcome=attempt.outcome,
            duration_ms=f"{elapsed * 1000:.2f}",
        )


def record_http_request(
    trace: RequestTrace,
    method: str,
    path: str,
    route_path: str | None,
    status: int,
    elapsed: float,
    error: Exception | None = None,
) -> None:
    label = route_path or "unmatched"
    known_method = method if method in {"GET", "HEAD", "POST", "OPTIONS"} else "other"
    HTTP_REQUESTS.labels(known_method, label, str(status)).inc()
    HTTP_DURATION.labels(label).observe(elapsed)

    log_event(
        logging.ERROR if error else logging.INFO,
        "request failed" if error else "request completed",
        exc_info=error,
        request_id=trace.request_id,
        method=method,
        path=path,
        status_code=status,
        duration_ms=f"{elapsed * 1000:.2f}",
        client_id=trace.client_id,
        route=trace.route,
        cache=trace.cache,
        provider=trace.provider,
        model=trace.model,
        attempts=trace.attempts,
        fallback=trace.fallback,
        stream=trace.stream,
        first_text_ms=trace.first_text_ms,
        usage=trace.usage,
    )


def record_first_text(provider: str) -> None:
    trace = current_trace()
    elapsed = perf_counter() - trace.started_at
    trace.first_text_ms = f"{elapsed * 1000:.2f}"
    FIRST_TEXT.labels(provider).observe(elapsed)


def record_stream_end(provider: str, outcome: str) -> None:
    current_trace().stream = outcome
    STREAMS.labels(provider, outcome).inc()


class TrackRequests:
    """ASGI middleware that gives each request an ID, then logs and counts it
    once the whole response has been sent, including streamed ones."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        trace = start_trace(uuid4().hex)
        scope.setdefault("state", {})["request_id"] = trace.request_id
        status = 500
        error = None

        async def send_with_id(message) -> None:
            nonlocal status

            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                MutableHeaders(scope=message)["X-Request-ID"] = trace.request_id

            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            status, error = 500, exc
            raise
        finally:
            path = scope["path"]
            route_path = getattr(scope.get("route"), "path", None)
            app = scope["app"]

            # FastAPI's own pages, such as /docs, don't set a route.
            if route_path is None and path in {
                app.docs_url, app.redoc_url, app.openapi_url
            }:
                route_path = path

            record_http_request(
                trace,
                scope["method"],
                path,
                route_path,
                status,
                perf_counter() - trace.started_at,
                error,
            )
