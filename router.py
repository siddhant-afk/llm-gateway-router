from httpx import AsyncClient

from providers.groq import GroqProvider
from schemas import ChatCompletionResponse, ChatRequest

class UnknownModelError(Exception):
    pass

class ModelRouter:
    def __init__(self,http_client : AsyncClient):
        self.providers = {
            "groq" : GroqProvider(http_client),
        }

        self.routes = {
            "balanced" : "groq"
        }

    async def complete(
            self, request : ChatRequest
    ) -> ChatCompletionResponse:
        provider_name = self.routes.get(request.model)

        if provider_name is None:
            raise UnknownModelError(request.model)

        provider = self.providers[provider_name]
        return await provider.complete(request)