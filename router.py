from httpx import AsyncClient
import httpx
from config import GROQ_FALLBACK_MODEL, GROQ_MODEL
from providers.groq import GroqProvider, RETRYABLE_STATUS_CODES
from schemas import ChatCompletionResponse, ChatRequest

class UnknownModelError(Exception):
    pass

class ModelRouter:
    def __init__(self,http_client : AsyncClient):
        self.providers = {
            "groq" : GroqProvider(http_client),
        }

        self.routes = {
            "balanced" : [model 
                          for model in (GROQ_MODEL, GROQ_FALLBACK_MODEL)
                          if model]
        }

    async def complete(
            self, request : ChatRequest
    ) -> ChatCompletionResponse:

        models = self.routes.get(request.model)

        if models is None:
            raise UnknownModelError(request.model)

        if not models:
            raise RuntimeError("No models are configrued for this route.")

        last_error = None

        for model in models:
            try:
                return await self.providers["groq"].complete(request,model)

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                    raise

                last_error = exc

        raise last_error