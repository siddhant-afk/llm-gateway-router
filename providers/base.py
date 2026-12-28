import asyncio
import math
import random
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from schemas import ChatCompletionResponse, ChatRequest, ChatUsage
from telemetry import provider_attempt

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3

# If a provider asks us to wait longer than this, give up on the model instead.
MAX_RETRY_AFTER_SECONDS = 5


class InvalidProviderResponseError(Exception):
    """The provider answered, but not with a usable chat completion."""


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Read Retry-After, which is either a number of seconds or an HTTP date."""
    value = response.headers.get("Retry-After")

    if value is None:
        return None

    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except ValueError:
            return None

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()

    return max(0.0, seconds) if math.isfinite(seconds) else None


def _unwrap_error(response: httpx.Response) -> httpx.Response:
    """Turn a 200 whose body holds an error into a response with that status.

    OpenRouter does this when a model fails after the request was accepted.
    """
    if response.status_code != 200:
        return response

    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return response

    if isinstance(code, int) and 400 <= code <= 599:
        return httpx.Response(
            code,
            content=response.content,
            request=response.request,
        )

    return response


@dataclass
class StreamEvent:
    """One piece of a streamed answer."""

    id: str
    created: int
    model: str
    text: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    usage: ChatUsage | None = None


class _Delta(BaseModel):
    content: str | None = None
    reasoning: str | None = None


class _StreamChoice(BaseModel):
    delta: _Delta
    finish_reason: Literal["stop", "length"] | None = None


class _GroqDetails(BaseModel):
    error: Any = None
    usage: ChatUsage | None = None


class _StreamPayload(BaseModel):
    id: str
    created: int
    model: str
    choices: list[_StreamChoice] = []
    usage: ChatUsage | None = None
    x_groq: _GroqDetails | None = None  # Groq reports usage and errors here.


def _is_event_stream(response: httpx.Response) -> bool:
    content_type = response.headers.get("Content-Type", "")
    return response.status_code == 200 and content_type.startswith("text/event-stream")


async def _event_data(response: httpx.Response) -> AsyncIterator[bytes]:
    """Yield the data of each server-sent event, skipping keep-alive comments.

    httpx's aiter_lines() isn't used because it also splits on characters such
    as U+2028, which can appear inside the JSON.
    """
    buffer = b""

    async for received in response.aiter_bytes():
        *lines, buffer = (buffer + received).split(b"\n")

        for line in lines:
            if line.startswith(b"data:"):
                yield line.removeprefix(b"data:").strip()

    if buffer.startswith(b"data:"):
        yield buffer.removeprefix(b"data:").strip()


def _parse_event(data: bytes) -> StreamEvent:
    # An error sent as an event lacks the required fields, so it fails here too.
    payload = _StreamPayload.model_validate_json(data)
    choice = payload.choices[0] if payload.choices else _StreamChoice(delta=_Delta())
    groq = payload.x_groq or _GroqDetails()

    if groq.error:
        raise ValueError("The provider stopped the stream early.")

    return StreamEvent(
        id=payload.id,
        created=payload.created,
        model=payload.model,
        text=choice.delta.content or "",
        reasoning=choice.delta.reasoning or "",
        finish_reason=choice.finish_reason,
        usage=payload.usage or groq.usage,
    )


class ChatProvider:
    """A provider with an OpenAI-style chat completions endpoint."""

    name: str
    url: str
    api_key: str | None

    def __init__(self, http_client: httpx.AsyncClient):
        self.http_client = http_client

    def _payload(self, request: ChatRequest, model: str) -> dict:
        if not self.api_key or not model:
            raise RuntimeError(f"Set the {self.name} API key and configure a model.")

        payload = {
            "model": model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
        }

        if request.max_completion_tokens is not None:
            payload["max_completion_tokens"] = request.max_completion_tokens

        return payload

    async def complete(self, request: ChatRequest, model: str) -> ChatCompletionResponse:
        response = await self._post_with_retries(self._payload(request, model))

        try:
            return ChatCompletionResponse.model_validate(response.json())
        except ValueError as exc:  # Invalid JSON, or JSON of the wrong shape.
            raise InvalidProviderResponseError(
                f"{self.name} returned an unexpected response."
            ) from exc

    async def stream(
        self, request: ChatRequest, model: str
    ) -> AsyncGenerator[StreamEvent]:
        """Yield the answer as it arrives. Close the generator when done."""
        response = await self._post_with_retries(
            {**self._payload(request, model), "stream": True}, stream=True
        )

        try:
            if not _is_event_stream(response):
                raise InvalidProviderResponseError(f"{self.name} did not send a stream.")

            async with aclosing(_event_data(response)) as events:
                async for data in events:
                    if data == b"[DONE]":
                        return

                    try:
                        event = _parse_event(data)
                    except ValueError as exc:
                        raise InvalidProviderResponseError(
                            f"{self.name} sent an unusable stream event."
                        ) from exc

                    yield event
        finally:
            await response.aclose()

    async def _send(self, payload: dict, stream: bool) -> httpx.Response:
        response = await self.http_client.send(
            self.http_client.build_request(
                "POST",
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            ),
            stream=stream,
        )

        if stream and _is_event_stream(response):
            return response

        try:
            await response.aread()
        finally:
            await response.aclose()

        return _unwrap_error(response)

    async def _post_with_retries(
        self, payload: dict, stream: bool = False
    ) -> httpx.Response:
        provider = self.name.lower()
        model = payload.get("model", "unknown")

        for attempt in range(MAX_ATTEMPTS):
            is_last_attempt = attempt == MAX_ATTEMPTS - 1
            delay = 0.5 * (2 ** attempt)

            try:
                with provider_attempt(provider, model, attempt + 1) as record:
                    response = await self._send(payload, stream)
                    record.outcome = str(response.status_code)
            except httpx.RequestError:
                if is_last_attempt:
                    raise
            else:
                retry_after = _retry_after_seconds(response)

                if (
                    response.status_code not in RETRYABLE_STATUS_CODES
                    or is_last_attempt
                    or (retry_after or 0) > MAX_RETRY_AFTER_SECONDS
                ):
                    response.raise_for_status()
                    return response

                if retry_after is not None:
                    delay = retry_after

            await asyncio.sleep(delay + random.uniform(0, 0.25))

        raise RuntimeError("Retry loop ended unexpectedly.")
