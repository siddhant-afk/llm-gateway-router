from fastapi import FastAPI,HTTPException,Request
import uvicorn
import time
from uuid import uuid4
from schemas import ChatRequest,ChatCompletionResponse
from contextlib import asynccontextmanager
import httpx
from pydantic import ValidationError
from config import GROQ_MODEL
from providers.groq import GroqProvider



@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(30.0),
    )

    try:
        yield
    finally:
        await app.state.http.aclose()

app = FastAPI(
    title="LLM Gateway",
    description="An LLM Gateway Router with fallbacks,rate limiting,caching,etc.",
    lifespan=lifespan
)



@app.get("/health")
def health():
    """Return a small response so we can tell whether the API is running."""
    return {"status" : "ok"}



@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(http_request: Request,
                           body : ChatRequest):

    if not GROQ_MODEL:
        raise HTTPException(
            status_code=500,
            detail="The provider model is not configured."
        )

    if body.model != GROQ_MODEL:
        raise HTTPException(
            status_code=400,
            detail = f"Use the configured model : {GROQ_MODEL}",
        )
    provider = GroqProvider(http_request.app.state.http)

    try:
        return await provider.complete(body)

    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Groq did not respond before the timeout."
        ) from exc
    
    except httpx.HTTPError as exc:
        
        raise HTTPException(
            status_code=502,
            detail="The request to Groq failed.",
        ) from exc
    
    except ValidationError as exc:
        raise HTTPException(
            status_code=502,
            detail="Groq returned an unexpected response."
        ) from exc



if __name__ == "__main__":
    uvicorn.run("main:app",
                host="127.0.0.1", 
                port=8000, 
                reload=True)