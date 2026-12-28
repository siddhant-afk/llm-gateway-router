import asyncio
import random
import httpx
from config import GROQ_API_KEY, GROQ_MODEL
from schemas import ChatCompletionResponse, ChatRequest

GROQ_CHAT_COMPLETIONS_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

RETRYABLE_STATUS_CODES = {429,500,502,503,504}
MAX_ATTEMPTS = 3

class GroqProvider:
    def __init__(self, http_client : httpx.AsyncClient):
        self.http_client = http_client

    async def complete(self, request :ChatRequest, model : str) -> ChatCompletionResponse:

        if not GROQ_API_KEY or not model:
            raise RuntimeError(
                "Set GROQ_API_KEY and configure a model."
            )

        payload = {
            "model" : model,
            "messages" : [
                message.model_dump() for message in request.messages
            ],
            "temperature" : request.temperature
        }

        if request.max_completion_tokens is not None:
            payload["max_completion_tokens"] = request.max_completion_tokens

        response = await self._post_with_retries(payload)

        return ChatCompletionResponse.model_validate(response.json())

    async def _post_with_retries(self,payload : dict) -> httpx.Response:
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = await self.http_client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers = {"Authorization" : f"Bearer {GROQ_API_KEY}"},
                    json=payload
                )

                if response.status_code not in RETRYABLE_STATUS_CODES:
                    response.raise_for_status()
                    return response

                if attempt == MAX_ATTEMPTS - 1:
                    response.raise_for_status()

            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == MAX_ATTEMPTS - 1:
                    raise

            delay = 0.5 * (2 ** attempt) + random.uniform(0,0.25)
            await asyncio.sleep(delay)
        
        raise RuntimeError("Retry loop ended unexpectedly.")


