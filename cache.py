import hashlib
import json
import logging
from time import time
from uuid import uuid4

import redis.asyncio as redis
from redis.exceptions import RedisError

from schemas import ChatCompletionResponse, ChatRequest

logger = logging.getLogger(__name__)

class RedisResponseCache:
    def __init__(self,client:redis.Redis, ttl_seconds : int = 300):
        self.client = client
        self.ttl_seconds = ttl_seconds

    def _key(self, client_id : int, request : ChatRequest) -> str:
        request_data = {
            "client_id" : client_id,
            "request" : request.model_dump(
            mode = "json",
            exclude_none=True,
            # How an answer is delivered doesn't change the answer.
            exclude={"stream", "stream_options"}
        )
        }

        canonical_json = json.dumps(
            request_data,
            sort_keys = True,
            separators = (",", ":")
        )

        digest = hashlib.sha256(
            canonical_json.encode("utf-8")
        ).hexdigest()

        return f"llm-gateway:chat-cache:v1:{digest}"
    
    async def get(
            self,client_id : int, request : ChatRequest
    ) -> ChatCompletionResponse | None:
        try:
            cached_json = await self.client.get(self._key(client_id, request))
        except RedisError:
            logger.warning("Cache read failed; treating it as a miss.")
            return None

        if cached_json is None:
            return None

        cached_response = ChatCompletionResponse.model_validate_json(
            cached_json
        )

        # Reuse the answer, but give this HTTP response a fresh envelope.
        return cached_response.model_copy(
            update={
                "id" : f"chatcmpl-cache-{uuid4().hex}",
                "created" : int(time())
            }
        )

    async def set(self,client_id : int, request : ChatRequest, response : ChatCompletionResponse) -> None:
        try:
            await self.client.set(
                self._key(client_id,request),
                response.model_dump_json(),
                ex = self.ttl_seconds
            )
        except RedisError:
            logger.warning("Cache write failed; returning the model response.")
        