from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_CHAT_COMPLETIONS_URL
)
from providers.base import ChatProvider


class OpenRouterProvider(ChatProvider):
    name = "OpenRouter"
    url = OPENROUTER_CHAT_COMPLETIONS_URL
    api_key = OPENROUTER_API_KEY
