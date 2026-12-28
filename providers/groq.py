from config import GROQ_API_KEY
from providers.base import ChatProvider

GROQ_CHAT_COMPLETIONS_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)


class GroqProvider(ChatProvider):
    name = "Groq"
    url = GROQ_CHAT_COMPLETIONS_URL
    api_key = GROQ_API_KEY
