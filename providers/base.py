import asyncio
import math
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from schemas import ChatCompletionResponse, ChatRequest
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


class ChatProvider:
    """A provider with an OpenAI-style chat completions endpoint."""

    name: str
    url: str
    api_key: str | None

    def __init__(self, http_client: httpx.AsyncClient):
        self.http_client = http_client

    async def complete(self, request: ChatRequest, model: str) -> ChatCompletionResponse:
        if not self.api_key or not model:
            raise RuntimeError(f"Set the {self.name} API key and configure a model.")

        payload = {
            "model": model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
        }

        if request.max_completion_tokens is not None:
            payload["max_completion_tokens"] = request.max_completion_tokens

        response = await self._post_with_retries(payload)

        try:
            return ChatCompletionResponse.model_validate(response.json())
        except ValueError as exc:  # Invalid JSON, or JSON of the wrong shape.
            raise InvalidProviderResponseError(
                f"{self.name} returned an unexpected response."
            ) from exc

    async def _post_with_retries(self, payload: dict) -> httpx.Response:
        provider = self.name.lower()
        model = payload.get("model", "unknown")

        for attempt in range(MAX_ATTEMPTS):
            is_last_attempt = attempt == MAX_ATTEMPTS - 1
            delay = 0.5 * (2 ** attempt)

            try:
                with provider_attempt(provider, model, attempt + 1) as record:
                    response = _unwrap_error(
                        await self.http_client.post(
                            self.url,
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            json=payload,
                        )
                    )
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
