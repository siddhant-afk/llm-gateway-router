import argparse
import asyncio

from database import SessionLocal
from db_models import APIClient


async def set_client_status(client_id: int, status: str) -> None:
    async with SessionLocal() as session:
        client = await session.get(APIClient, client_id)

        if client is None:
            raise SystemExit(f"No API client found with id={client_id}")

        client.is_active = status == "active"
        await session.commit()

        print(f"Client id={client.id} is now {status}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("client_id", type=int)
    parser.add_argument("status", choices=["active", "inactive"])
    args = parser.parse_args()

    asyncio.run(set_client_status(args.client_id, args.status))


if __name__ == "__main__":
    main()