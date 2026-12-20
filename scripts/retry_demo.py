import asyncio
import httpx

from providers.groq import GroqProvider

attempts = 0

def fake_groq(request : httpx.Request) -> httpx.Response:
    global attempts
    attempts += 1

    if attempts == 1:
        return httpx.Response(503,json={"error" : "temporary failure"})

    return httpx.Response(200,json={"ok" : True})

async def main():
    transport = httpx.MockTransport(fake_groq)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GroqProvider(client)
        response = await provider._post_with_retries({"test" : True})

        print("Attempts:",attempts)
        print("Final status:",response.status_code)

asyncio.run(main())