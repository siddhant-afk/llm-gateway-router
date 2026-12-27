import argparse
import asyncio
import hashlib
import secrets

from database import SessionLocal
from db_models import APIClient


async def create_client(name: str, monthly_token_limit: int) -> None:
    api_key = f"gw_{secrets.token_urlsafe(32)}"
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()

    async with SessionLocal() as session:
        client = APIClient(
            name=name,
            key_hash=key_hash,
            monthly_token_limit=monthly_token_limit,
        )
        session.add(client)
        await session.commit()

        print(f"Created client id={client.id}, name={client.name}")
        print("Copy this API key now; the database stores only its hash:")
        print(api_key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--monthly-token-limit",
        type=int,
        default=100_000,
    )
    args = parser.parse_args()

    if args.monthly_token_limit <= 0:
        parser.error("--monthly-token-limit must be greater than zero")

    asyncio.run(create_client(args.name, args.monthly_token_limit))


if __name__ == "__main__":
    main()