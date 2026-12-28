from typing import Literal
from pydantic import BaseModel, Field

class ChatMessage(BaseModel):
    role : Literal["system","user","assistant"]
    content : str = Field(min_length=1)

class StreamOptions(BaseModel):
    include_usage : bool = False

class ChatRequest(BaseModel):
    model : str
    messages : list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.7,ge=0.0,le=2.0)
    max_completion_tokens : int | None = Field(default=None, ge=1)
    stream : bool = False
    stream_options : StreamOptions | None = None

class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content : str

class ChatChoice(BaseModel):
    index : int
    message: AssistantMessage
    finish_reason: Literal["stop","length"] | None = None

class ChatCompletionResponse(BaseModel):
    id : str
    object : Literal["chat.completion"] = "chat.completion"
    created : int
    model : str
    choices : list[ChatChoice] = Field(min_length=1)
    usage : ChatUsage | None = None

class ChatUsage(BaseModel):
    prompt_tokens : int
    completion_tokens : int
    total_tokens : int

class UsageSummary(BaseModel):
    request_count : int
    prompt_tokens : int
    completion_tokens : int
    total_tokens : int
    monthly_token_limit : int
    remaining_tokens : int

class ModelInfo(BaseModel):
    id : str
    object : Literal["model"] = "model"
    owned_by : str = "llm-gateway"

class ModelListResponse(BaseModel):
    object : Literal["list"] = "list"
    data : list[ModelInfo]