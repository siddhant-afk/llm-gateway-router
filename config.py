import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()


class ConfigError(Exception):
    """The gateway can't run with its current settings."""


def _read(name : str, default : str | None = None) -> str | None:
    """Read a setting, treating a blank value as missing."""
    return os.getenv(name, "").strip() or default


GROQ_API_KEY = _read("GROQ_API_KEY")
GROQ_MODEL = _read("GROQ_MODEL")
GROQ_FALLBACK_MODEL = _read("GROQ_FALLBACK_MODEL")
REDIS_URL = _read("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = _read("DATABASE_URL", "sqlite+aiosqlite:///./gateway.db")
GATEWAY_API_KEY = _read("GATEWAY_API_KEY")
OPENROUTER_API_KEY = _read("OPENROUTER_API_KEY")
OPENROUTER_CHAT_COMPLETIONS_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)
OPENROUTER_MODEL = _read("OPENROUTER_MODEL", "openrouter/free")
_demo_mode = _read("DEMO_MODE", "false").lower()
PUBLIC_DEMO = _demo_mode == "public"
DEMO_MODE = PUBLIC_DEMO or _demo_mode in {"true", "1", "yes", "on"}
# The header in which the host's proxy sends the caller's address. Only set this
# if the proxy always overwrites it, or callers could send any address they like.
CLIENT_IP_HEADER = _read("CLIENT_IP_HEADER")
METRICS_TOKEN = _read("METRICS_TOKEN")


def _is_redis_url(url : str) -> bool:
    try:
        parts = urlsplit(url)
        parts.port  # Raises ValueError if the port isn't a valid number.
    except ValueError:
        return False

    return parts.scheme in {"redis", "rediss", "unix"}


def validate_settings() -> None:
    """Report every problem at once. Messages must not contain setting values,
    since keys and URLs can hold secrets."""
    problems = []

    if not GROQ_API_KEY and not OPENROUTER_API_KEY:
        problems.append("Set GROQ_API_KEY, OPENROUTER_API_KEY or both.")

    if GROQ_API_KEY and not (GROQ_MODEL or GROQ_FALLBACK_MODEL):
        problems.append("GROQ_API_KEY is set, so GROQ_MODEL is needed too.")

    if not _is_redis_url(REDIS_URL):
        problems.append(
            "REDIS_URL must look like redis://localhost:6379/0."
        )

    if problems:
        raise ConfigError("Invalid settings: " + " ".join(problems))
