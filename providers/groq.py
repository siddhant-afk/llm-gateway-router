import httpx
from config import GROQ_API_KEY, GROQ_MODEL
from schemas import ChatCompletionResponse, ChatRequest

GROQ_CHAT_COMPLETIONS_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

class GroqProvider:
    def __init__(self, http_client : httpx.AsyncClient):
        self.http_client = http_client

    async def complete(self, request :ChatRequest) -> ChatCompletionResponse:

        if not GROQ_API_KEY or not GROQ_MODEL:
            raise RuntimeError(
                "Set GROQ_API_KEY and GROQ_MODEL in your .env file."
            )

        payload = {
            "model" : GROQ_MODEL,
            "messages" : [
                message.model_dump() for message in request.messages
            ],
            "temperature" : request.temperature
        }

        response = await self.http_client.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={"Authorization" : f"Bearer {GROQ_API_KEY}"},
            json = payload
        )

        response.raise_for_status()

        return ChatCompletionResponse.model_validate(response.json())


