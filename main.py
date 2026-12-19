from fastapi import FastAPI
import uvicorn
import time
from uuid import uuid4
from schemas import ChatRequest,ChatCompletionResponse

app = FastAPI(
    title="LLM Gateway",
    description="An LLM Gateway Router with fallbacks,rate limiting,caching,etc."
)



@app.get("/health")
def health():
    """Return a small response so we can tell whether the API is running."""
    return {"status" : "ok"}

if __name__ == "__main__":
    uvicorn.run("main:app",
                host="127.0.0.1", 
                port=8000, 
                reload=True)



@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
def create_chat_completion(request: ChatRequest):
    return {
        "id" : f"chatcmpl-{uuid4().hex}",
        "created": int(time.time()),
        "model" : request.model,
        "choices" : [
            {
                "index" : 0,
                "message" : {
                    "role" : "assistant",
                    "content" : "Provider integration comes next.",
                },
                "finish_reason" : "stop",
            }
        ]
    }