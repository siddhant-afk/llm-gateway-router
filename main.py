from fastapi import FastAPI
import uvicorn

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