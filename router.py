import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable
from itertools import groupby
from time import monotonic

import httpx
from httpx import AsyncClient

from circuit_breaker import CircuitBreaker, CircuitOpenError
from config import (
    GROQ_API_KEY,
    GROQ_FALLBACK_MODEL,
    GROQ_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL
)
from providers.base import InvalidProviderResponseError, StreamEvent
from providers.groq import GroqProvider
from providers.openrouter import OpenRouterProvider
from schemas import ChatCompletionResponse, ChatRequest
from streaming import ChatStream, StreamLimits
from telemetry import (
    FALLBACKS,
    PROVIDER_RETRIES,
    PROVIDER_SKIPS,
    current_trace,
    log_event
)

# These mean the request itself is bad, so another model won't help and the
# provider isn't at fault.
REQUEST_ERROR_STATUS_CODES = {400, 413, 422}

# How often a stream's last model is tried if it sends no text in time. There is
# nothing left to fall back to, and openrouter/free may pick another model.
LAST_MODEL_TRIES = 3


class UnknownModelError(Exception):
    pass


class ModelTimeoutError(httpx.ReadTimeout):
    """A model used up the time the gateway allowed it."""


class ModelRouter:
    def __init__(
        self,
        http_client : AsyncClient,
        total_timeout : float = 60,
        first_text_timeout : float = 15
    ):
        self.total_timeout = total_timeout
        self.first_text_timeout = first_text_timeout
        self.stream_limits = StreamLimits()

        self.providers = {
            "groq" : GroqProvider(http_client),
            "openrouter" : OpenRouterProvider(http_client)
        }

        balanced_route = []

        if GROQ_API_KEY:
            balanced_route += [
                ("groq",model) for model in (GROQ_MODEL,GROQ_FALLBACK_MODEL) if model
            ]

        if OPENROUTER_API_KEY:
            balanced_route.append(("openrouter", OPENROUTER_MODEL))

        self.routes = {
            "balanced" : balanced_route
        }

        if OPENROUTER_API_KEY:
            self.routes["openrouter-free"] = [
                ("openrouter", OPENROUTER_MODEL)
            ]

        self.circuit_breakers = self._new_breakers()

    def _new_breakers(self) -> dict[str, CircuitBreaker]:
        return {
            name : CircuitBreaker(failure_threshold=3, reset_timeout=15)
            for name in self.providers
        }

    def with_own_breakers(self) -> "ModelRouter":
        """The same router, except that failures on one don't affect the other."""
        router = copy.copy(self)
        router.circuit_breakers = self._new_breakers()
        return router

    async def complete(
        self,
        request: ChatRequest,
    ) -> ChatCompletionResponse:
        async def call(
            provider_name : str, model : str, _ : list[StreamEvent]
        ) -> ChatCompletionResponse:
            return await self.providers[provider_name].complete(request, model)

        provider_name, result = await self._first_success(request, call)
        await self.circuit_breakers[provider_name].record_success()
        return result

    async def stream(self, request : ChatRequest) -> ChatStream:
        """Return once an answer has started, which is the last point where
        another model can take over. The caller must close the result."""
        async def call(
            provider_name : str, model : str, started : list[StreamEvent]
        ) -> ChatStream:
            events = self.providers[provider_name].stream(request, model)

            try:
                async for event in events:
                    started.append(event)

                    if event.text or event.finish_reason:
                        return ChatStream(
                            provider_name,
                            request,
                            started,
                            events,
                            self.circuit_breakers[provider_name],
                            self.stream_limits
                        )

                raise InvalidProviderResponseError("The stream had no answer.")
            except BaseException:
                await events.aclose()
                raise

        _, stream = await self._first_success(request, call, streaming=True)
        return stream

    async def _first_success[Result : (ChatCompletionResponse, ChatStream)](
        self,
        request : ChatRequest,
        call : Callable[[str, str, list[StreamEvent]], Awaitable[Result]],
        streaming : bool = False
    ) -> tuple[str, Result]:
        """Try the route's models in order. On success, the caller must report
        the result to the provider's circuit breaker."""
        route = self.routes.get(request.model)

        if route is None:
            raise UnknownModelError(request.model)

        if not route:
            raise RuntimeError("No models are configured for this route.")

        trace = current_trace()
        first_choice = route[0]
        deadline = monotonic() + self.total_timeout
        models_left = len(route)
        last_error = None

        for provider_name, entries in groupby(route, key=lambda entry: entry[0]):
            models = [model for _, model in entries]
            breaker = self.circuit_breakers[provider_name]

            try:
                await breaker.before_call()
            except CircuitOpenError:
                PROVIDER_SKIPS.labels(provider_name).inc()
                trace.steps.append({
                    "provider" : provider_name,
                    "outcome" : "circuit_open"
                })
                log_event(
                    logging.WARNING,
                    "provider skipped",
                    request_id=trace.request_id,
                    provider=provider_name,
                    reason="circuit_open"
                )
                models_left -= len(models)
                continue

            try:
                for model in models:
                    # Split the remaining time between the remaining models, so
                    # one that hangs can't use up the time meant for fallbacks.
                    time_limit = max(0, deadline - monotonic()) / models_left
                    models_left -= 1
                    tries = 1

                    # Only a stream shows whether an answer has started. A normal
                    # request may just be writing a long one.
                    if streaming and models_left:
                        time_limit = min(time_limit, self.first_text_timeout)
                    elif streaming:
                        tries = LAST_MODEL_TRIES

                    try:
                        result = await self._call(
                            call, provider_name, model, time_limit, tries
                        )
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in REQUEST_ERROR_STATUS_CODES:
                            raise

                        last_error = exc
                    except (httpx.RequestError, InvalidProviderResponseError) as exc:
                        last_error = exc
                    else:
                        trace.provider = provider_name
                        trace.model = result.model
                        trace.fallback = (provider_name, model) != first_choice

                        if trace.fallback:
                            FALLBACKS.labels(request.model, provider_name).inc()

                        return provider_name, result

                    log_event(
                        logging.WARNING,
                        "model failed",
                        request_id=trace.request_id,
                        provider=provider_name,
                        model=model,
                        error=type(last_error).__name__
                    )

                # Counted once per request, and only if all its models failed.
                await breaker.record_failure()

            except BaseException:
                # A bad request or a cancelled call says nothing about the
                # provider's health, but the recovery probe must be freed.
                breaker.release_probe()
                raise

        if last_error is not None:
            raise last_error

        raise CircuitOpenError("Every provider for this route is unavailable.")

    async def _call[Result](
        self,
        call : Callable[[str, str, list[StreamEvent]], Awaitable[Result]],
        provider_name : str,
        model : str,
        time_limit : float,
        tries : int
    ) -> Result:
        """Call a model, trying again if it's too slow and there are tries left.
        The last try gets all the remaining time."""
        deadline = monotonic() + time_limit

        while True:
            tries -= 1
            remaining = max(0, deadline - monotonic())
            limit = min(remaining, self.first_text_timeout) if tries else remaining
            received : list[StreamEvent] = []

            try:
                async with asyncio.timeout(limit):
                    return await call(provider_name, model, received)
            except TimeoutError as exc:
                log_event(
                    logging.WARNING,
                    "model timed out",
                    request_id=current_trace().request_id,
                    provider=provider_name,
                    model=model,
                    # openrouter/free only names the model it chose here.
                    chosen_model=received[0].model if received else None,
                    sent="reasoning" if any(
                        event.reasoning for event in received
                    ) else "nothing",
                    waited_ms=f"{limit * 1000:.0f}"
                )

                if limit >= remaining:
                    raise ModelTimeoutError(
                        f"{provider_name} used up its time limit."
                    ) from exc

                PROVIDER_RETRIES.labels(provider_name, model).inc()
