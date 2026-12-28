from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_CHAT_COMPLETIONS_URL
)
from providers.base import ChatProvider
from schemas import ChatRequest


class OpenRouterProvider(ChatProvider):
    name = "OpenRouter"
    url = OPENROUTER_CHAT_COMPLETIONS_URL
    api_key = OPENROUTER_API_KEY

    def _payload(self, request : ChatRequest, model : str) -> dict:
        # Most free models reason before answering, which callers see as silence.
        return {
            **super()._payload(request, model),
            "reasoning" : {"effort" : "low"}
        }
