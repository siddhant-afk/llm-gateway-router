import asyncio
import hashlib

from sqlalchemy import select

from config import GATEWAY_API_KEY
from database import SessionLocal
from db_models import APIClient

async def main():
    if not GATEWAY_API_KEY:
        raise RuntimeError("GATEWAY_API_KEY is missing from your .env file.")

    key_hash = hashlib.sha256(GATEWAY_API_KEY.encode()).hexdigest()

    async with SessionLocal() as session:
        existing_client = await session.scalar(
            select(APIClient).where(APIClient.key_hash == key_hash)
        )

        if existing_client is not None:
            print(f"Client already registered: id={existing_client.id}")
            return

        client = APIClient(
            name = "local-development",
            key_hash = key_hash
        )
        session.add(client)
        await session.commit()

        print(f"Registered client: id={client.id}")

if __name__ == "__main__":
    asyncio.run(main())