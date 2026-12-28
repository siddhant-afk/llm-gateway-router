"""A page that shows what the gateway does, installed only if DEMO_MODE is on.

Callers can simulate a Groq outage, which only they are affected by. Normally the
page asks for a gateway key. In a public demo, visitors get a limited one instead.
"""

import json
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.datastructures import Headers, MutableHeaders

from providers.groq import GroqProvider
from router import ModelRouter
from telemetry import current_trace, logger
from visitors import MAX_PROMPT_CHARACTERS, create_visitor

MAX_OUTAGE_ROUTERS = 1000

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


def outage_requested() -> bool:
    return _groq_is_down.get()


def router_for(app: FastAPI, client_id: int) -> ModelRouter:
    """The router to use. During a simulated outage, each client has its own
    circuit breakers, so that Groq isn't skipped for anyone else."""
    if not outage_requested():
        return app.state.router

    routers = app.state.outage_routers
    router = routers.pop(client_id, None) or app.state.router.with_own_breakers()
    routers[client_id] = router  # Now the most recently used.

    if len(routers) > MAX_OUTAGE_ROUTERS:
        routers.popitem(last=False)

    return router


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


def install(app: FastAPI, public: bool) -> None:
    logger.warning(
        "Public demo is on: anyone who can open /demo can send a limited "
        "number of prompts."
        if public else
        "Demo mode is on: callers can simulate a Groq outage and see how their "
        "requests are routed."
    )
    app.state.outage_routers = OrderedDict()
    app.add_middleware(DemoMiddleware)
    page = PAGE.read_text(encoding="utf-8")

    if public:
        page = page.replace("<body>", f'<body data-public="{MAX_PROMPT_CHARACTERS}">')

        @app.get("/", include_in_schema=False)
        def home() -> RedirectResponse:
            return RedirectResponse("/demo")

        @app.post("/demo/key", include_in_schema=False)
        async def demo_key(request: Request) -> JSONResponse:
            return JSONResponse(
                {"key": await create_visitor(request)},
                headers={"Cache-Control": "no-store"},
            )

    @app.get("/demo", include_in_schema=False)
    def demo_page() -> HTMLResponse:
        return HTMLResponse(page, headers=PAGE_HEADERS)
