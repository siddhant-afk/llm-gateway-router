"""Streamed chat answers, sent to the caller as server-sent events."""

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from math import ceil
from time import monotonic

import anyio
import httpx
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse

from circuit_breaker import CircuitBreaker
from providers.base import InvalidProviderResponseError, StreamEvent
from schemas import (
    AssistantMessage,
    ChatChoice,
    ChatCompletionResponse,
    ChatRequest,
    ChatUsage
)
from telemetry import current_trace, log_event

# Longest silence allowed once an answer has started.
IDLE_TIMEOUT_SECONDS = 30
# Usage arrives just after the last text, so don't keep the caller waiting.
USAGE_TIMEOUT_SECONDS = 5
MAX_DURATION_SECONDS = 600


class StreamInterruptedError(Exception):
    """The provider failed after part of the answer was sent."""


@dataclass
class StreamLimits:
    idle: float = IDLE_TIMEOUT_SECONDS
    usage: float = USAGE_TIMEOUT_SECONDS
    total: float = MAX_DURATION_SECONDS


class ChatStream:
    """An answer that has started arriving from a provider.

    Always call close(), which also reports the result to the circuit breaker.
    """

    def __init__(
        self,
        provider : str,
        request : ChatRequest,
        started : list[StreamEvent],
        events : AsyncGenerator[StreamEvent],
        breaker : CircuitBreaker,
        limits : StreamLimits
    ):
        self.provider = provider
        self.id = started[0].id
        self.created = started[0].created
        self.model = started[0].model

        self.content = ""
        self.finish_reason : str | None = None
        self.usage : ChatUsage | None = None
        self.failed = False

        self._request = request
        self._started = started
        self._events = events
        self._breaker = breaker
        self._limits = limits
        self._deadline = monotonic() + limits.total
        self._reasoning_bytes = 0

        for event in started:
            self._note(event)

    @property
    def outcome(self) -> str:
        if self.finish_reason is not None:
            return "completed"

        return "failed" if self.failed else "disconnected"

    async def text(self) -> AsyncIterator[str]:
        """Yield the answer piece by piece."""
        for event in self._started:
            if event.text:
                yield event.text

        while (event := await self._next()) is not None:
            self._note(event)
            if event.text:
                yield event.text

    def _note(self, event : StreamEvent) -> None:
        self.content += event.text
        self._reasoning_bytes += len(event.reasoning.encode())
        self.finish_reason = event.finish_reason or self.finish_reason
        self.usage = event.usage or self.usage

    async def _next(self) -> StreamEvent | None:
        finished = self.finish_reason is not None
        limit = self._limits.usage if finished else self._limits.idle
        limit = max(0, min(limit, self._deadline - monotonic()))

        try:
            async with asyncio.timeout(limit):
                event = await anext(self._events, None)

            if event is None and not finished:
                raise InvalidProviderResponseError("The stream ended early.")

            return event
        except (TimeoutError, httpx.RequestError, InvalidProviderResponseError) as exc:
            if finished:
                return None  # The answer is complete; only its usage is missing.

            self.failed = True
            log_event(
                logging.WARNING,
                "stream failed",
                request_id=current_trace().request_id,
                provider=self.provider,
                model=self.model,
                error=type(exc).__name__
            )
            raise StreamInterruptedError from exc

    def usage_or_estimate(self) -> ChatUsage:
        """Providers report usage last, so an interrupted answer has none.
        Estimate it at four bytes per token, so it still counts."""
        if self.usage is not None:
            return self.usage

        prompt_bytes = sum(len(m.content.encode()) for m in self._request.messages)
        prompt = ceil(prompt_bytes / 4)
        completion = ceil((len(self.content.encode()) + self._reasoning_bytes) / 4)

        return ChatUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion
        )

    def to_response(self) -> ChatCompletionResponse:
        """The complete answer, in the same form as an unstreamed one."""
        return ChatCompletionResponse(
            id=self.id,
            created=self.created,
            model=self.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=AssistantMessage(content=self.content),
                    finish_reason=self.finish_reason
                )
            ],
            usage=self.usage
        )

    async def close(self) -> None:
        try:
            await self._events.aclose()
        finally:
            if self.outcome == "completed":
                await self._breaker.record_success()
            elif self.outcome == "failed":
                await self._breaker.record_failure()
            else:
                # The caller left, which says nothing about the provider.
                self._breaker.release_probe()


def _sse(data : dict) -> str:
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n"


def _chunk(
    answer : ChatStream | ChatCompletionResponse,
    delta : dict | None = None,
    finish_reason : str | None = None,
    usage : ChatUsage | None = None
) -> str:
    chunk = {
        "id" : answer.id,
        "object" : "chat.completion.chunk",
        "created" : answer.created,
        "model" : answer.model,
        "choices" : []
    }

    if usage is not None:
        chunk["usage"] = usage.model_dump()
    else:
        chunk["choices"] = [
            {"index" : 0, "delta" : delta or {}, "finish_reason" : finish_reason}
        ]

    return _sse(chunk)


def _ending(
    answer : ChatStream | ChatCompletionResponse,
    finish_reason : str | None,
    include_usage : bool
) -> list[str]:
    events = [_chunk(answer, finish_reason=finish_reason)]

    if include_usage and answer.usage is not None:
        events.append(_chunk(answer, usage=answer.usage))

    return [*events, "data: [DONE]\n\n"]


def _headers(cache_status : str) -> dict[str, str]:
    return {
        "X-Cache-Status" : cache_status,
        "Cache-Control" : "no-cache",
        "X-Accel-Buffering" : "no"  # Stops nginx from holding the text back.
    }


class ChatStreamResponse(StreamingResponse):
    """Sends a ChatStream, and runs on_finish exactly once however it ends."""

    def __init__(
        self,
        stream : ChatStream,
        include_usage : bool,
        on_text : Callable[[], Awaitable[None]],
        on_finish : Callable[[], Awaitable[None]]
    ):
        super().__init__(
            self._body(),
            media_type="text/event-stream",
            headers=_headers("MISS")
        )
        self._stream = stream
        self._include_usage = include_usage
        self._on_text = on_text
        self._on_finish = on_finish
        self._finished = False

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            await self._finish()

    async def _finish(self) -> None:
        if self._finished:
            return

        self._finished = True

        # A disconnect cancels this request, but the clean-up must still run.
        with anyio.CancelScope(shield=True):
            await self._on_finish()

    async def _body(self) -> AsyncIterator[str]:
        delta = {"role" : "assistant"}

        try:
            async for text in self._stream.text():
                yield _chunk(self._stream, {**delta, "content" : text})
                delta = {}
                await self._on_text()
        except StreamInterruptedError:
            await self._finish()
            yield _sse({
                "error" : {
                    "message" : "The model provider stopped before finishing the answer.",
                    "type" : "provider_error",
                    "code" : 502
                }
            })
            return

        # Finish before the last event, so that a caller who reacts to it finds
        # its usage recorded and its lock free.
        await self._finish()

        if delta:
            yield _chunk(self._stream, {**delta, "content" : ""})

        for event in _ending(
            self._stream, self._stream.finish_reason, self._include_usage
        ):
            yield event


def cached_stream_response(
    answer : ChatCompletionResponse, include_usage : bool
) -> StreamingResponse:
    """Send a saved answer in the form a streaming caller expects."""
    choice = answer.choices[0]

    async def body() -> AsyncIterator[str]:
        yield _chunk(
            answer, {"role" : "assistant", "content" : choice.message.content}
        )
        for event in _ending(answer, choice.finish_reason, include_usage):
            yield event

    return StreamingResponse(
        body(), media_type="text/event-stream", headers=_headers("HIT")
    )
