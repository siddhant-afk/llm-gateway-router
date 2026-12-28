"""A page that shows what the gateway does, installed only if DEMO_MODE is on.

It lets callers simulate a Groq outage, so it must stay off in production.
"""

import json
from contextvars import ContextVar
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from starlette.datastructures import Headers, MutableHeaders

from providers.groq import GroqProvider
from telemetry import current_trace, logger

PAGE = Path(__file__).with_name("demo.html")

# The page needs nothing from other sites, so don't let it load or send anything.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; connect-src 'self'; img-src data:; "
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}

_groq_is_down: ContextVar[bool] = ContextVar("groq_is_down", default=False)


async def fail_if_groq_is_down(request: httpx.Request) -> None:
    """httpx request hook. Failing here, instead of in the router, means that
    retries, fallback and the circuit breaker all react as they really would."""
    if _groq_is_down.get() and str(request.url) == GroqProvider.url:
        raise httpx.ConnectError("Simulated Groq outage.", request=request)


class DemoMiddleware:
    """Reads the outage switch, and tells the page how a request was routed."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        _groq_is_down.set(Headers(scope=scope).get("X-Demo-Outage") == "groq")
        trace = current_trace()

        async def send_with_trace(message) -> None:
            if message["type"] == "http.response.start" and trace.route is not None:
                MutableHeaders(scope=message)["X-Demo-Trace"] = json.dumps(
                    {"cache": trace.cache, "steps": trace.steps}
                )

            await send(message)

        await self.app(scope, receive, send_with_trace)


def install(app: FastAPI) -> None:
    logger.warning(
        "Demo mode is on: callers can simulate a Groq outage. "
        "Don't use it in production."
    )
    app.add_middleware(DemoMiddleware)

    @app.get("/demo", include_in_schema=False)
    def demo_page() -> HTMLResponse:
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers=PAGE_HEADERS)
