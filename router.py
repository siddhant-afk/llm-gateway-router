from httpx import AsyncClient
import httpx
from config import GROQ_FALLBACK_MODEL, GROQ_MODEL
from providers.groq import GroqProvider, RETRYABLE_STATUS_CODES
from schemas import ChatCompletionResponse, ChatRequest
from circuit_breaker import CircuitBreaker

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

        self.circuit_breaker = CircuitBreaker(failure_threshold=3, reset_timeout=15)

    async def complete(
        self,
        request: ChatRequest,
    ) -> ChatCompletionResponse:
        models = self.routes.get(request.model)

        if models is None:
            raise UnknownModelError(request.model)

        if not models:
            raise RuntimeError("No models are configured for this route.")

        await self.circuit_breaker.before_call()

        try:
            last_error = None

            for model in models:
                try:
                    result = await self.providers["groq"].complete(request, model)
                    await self.circuit_breaker.record_success()
                    return result

                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    last_error = exc

                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                        raise

                    last_error = exc

            if last_error is not None:
                raise last_error

            raise RuntimeError("All configured models failed.")

        except Exception:
            await self.circuit_breaker.record_failure()
            raise