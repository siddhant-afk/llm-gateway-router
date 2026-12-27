import secrets
import hashlib

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from database import SessionLocal
from db_models import APIClient

from config import GATEWAY_API_KEY

from sqlalchemy import select

gateway_key_header = APIKeyHeader(
    name="X-Gateway-Key",
    auto_error=False
)

async def require_gateway_key(
        api_key : str | None = Security(gateway_key_header)
) -> APIClient:

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing gateway API key."
        )

    key_hash = hashlib.sha256(api_key.encode()).hexdigest()

    async with SessionLocal() as session:
        client = await session.scalar(
            select(APIClient).where(
                APIClient.key_hash == key_hash,
                APIClient.is_active.is_(True)
            )
        )

    if client is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or inactive gateway API key."
        )

    return client