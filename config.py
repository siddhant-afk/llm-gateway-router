import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY")