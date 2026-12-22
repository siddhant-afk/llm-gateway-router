import asyncio
import sys
from pathlib import Path


import httpx


sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from config import GROQ_FALLBACK_MODEL, GROQ_MODEL
from router import ModelRouter
from schemas import (
    AssistantMessage,
    ChatChoice,
    ChatRequest,
    ChatCompletionResponse
)

class FakeGroqProvider:
    async def complete(self,request, model):
        if model == GROQ_MODEL:
            raise httpx.ConnectError("Simulated primary model failure")

        return ChatCompletionResponse(
            id = "fallback-demo",
            created=0,
            model=model,
            choices=[
                ChatChoice(
                    index = 0,
                    message= AssistantMessage(content="Backup model was used."),
                    finish_reason="stop"
                )
            ]
        )

async def main():
    if not GROQ_MODEL or not GROQ_FALLBACK_MODEL:
        raise RuntimeError("Configure both Groq model IDs in .env")

    if GROQ_MODEL == GROQ_FALLBACK_MODEL:
        raise RuntimeError("Primary and fallback model IDs must differ.")

    async with httpx.AsyncClient() as client:
        router = ModelRouter(client)
        router.providers["groq"] = FakeGroqProvider()

        request = ChatRequest(
        model = "balanced",
        messages = [
            {"role" : "user", "content" : "Test the fallback path."}
        ])

        response = await router.complete(request)
        print(f"Response came from : {response.model}")
        print(response.choices[0].message.content)

if __name__ == "__main__":
    asyncio.run(main())
