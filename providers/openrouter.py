import httpx

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_CHAT_COMPLETIONS_URL
)

from schemas import ChatCompletionResponse, ChatRequest

class OpenRouterProvider:
    def __init__(self,http_client : httpx.AsyncClient):
        self.http_client = http_client

    async def complete(
            self, request : ChatRequest, model : str
    ) -> ChatCompletionResponse:
        
        if not OPENROUTER_API_KEY:
            raise RuntimeError("Set OPENROUTER_API_KEY in your .env file.")

        payload = {
            "model" : model,
            "messages" : [
                message.model_dump(exclude_none = True)
                for message in request.messages
            ],
            "temperature" : request.temperature
        }

        if request.max_completion_tokens is not None:
            payload["max_completion_tokens"] = request.max_completion_tokens

        response = await self.http_client.post(
            OPENROUTER_CHAT_COMPLETIONS_URL,
            headers={
                "Authorization" : f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type" : "application/json"
            },
            json = payload
        )

        response.raise_for_status()

        return ChatCompletionResponse.model_validate(response.json())