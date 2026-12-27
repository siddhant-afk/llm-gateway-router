import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from config import GATEWAY_API_KEY

gateway_key_header = APIKeyHeader(
    name="X-Gateway-Key",
    auto_error=False
)

async def require_gateway_key(
        api_key : str | None = Security(gateway_key_header)
) -> None:
    if not GATEWAY_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Gateway authentication is not configured."
        )

    if api_key is None or not secrets.compare_digest(api_key, GATEWAY_API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid gateway API key."
        )