import asyncio

import httpx

from router import ModelRouter
from schemas import ChatMessage, ChatRequest


class UnavailableGroqProvider:
    async def complete(self, request: ChatRequest, model: str):
        raise httpx.ConnectError(
            "Simulated Groq connection failure.",
            request=httpx.Request(
                "POST",
                "https://api.groq.com/openai/v1/chat/completions",
            ),
        )


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as http_client:
        router = ModelRouter(http_client)

        # Simulate both configured Groq model attempts failing.
        router.providers["groq"] = UnavailableGroqProvider()

        request = ChatRequest(
            model="balanced",
            messages=[
                ChatMessage(
                    role="user",
                    content="Reply with one short sentence.",
                )
            ],
            temperature=0.4,
        )

        response = await router.complete(request)

        print(f"Successful fallback model: {response.model}")
        print(f"Reply: {response.choices[0].message.content}")


if __name__ == "__main__":
    asyncio.run(main())