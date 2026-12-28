"""Run from the repository root with python -m lessons.serve."""
import os
import json
from threading import Lock

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .mini import Mini


class Request(BaseModel):
    text: str = Field(pattern=r"\S")
    count: int = Field(default=4, ge=1, le=256)
    temperature: float = Field(default=0, ge=0, le=10)
    top_k: int = Field(default=0, ge=0, le=131072)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0)


class CompletionRequest(BaseModel):
    model: str = "local"
    prompt: str = Field(pattern=r"\S")
    count: int = Field(default=4, ge=1, le=256)
    temperature: float = Field(default=0, ge=0, le=10)
    top_k: int = Field(default=0, ge=0, le=131072)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0)


class Message(BaseModel):
    role: str = Field(pattern=r"^(system|user|assistant)$")
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    model: str = "local"
    messages: list[Message] = Field(min_length=1, max_length=32)
    count: int = Field(default=4, ge=1, le=256)
    temperature: float = Field(default=0, ge=0, le=10)
    top_k: int = Field(default=0, ge=0, le=131072)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0)


def create_app(engine):
    app = FastAPI()
    lock = Lock()

    @app.post("/generate")
    def generate(req: Request):
        with lock:
            return {"text": engine.generate(req.text, req.count, req.temperature,
                                             req.top_k, req.top_p, req.seed)}

    @app.post("/generate/stream")
    def stream(req: Request):
        def events():
            with lock:
                for piece in engine.stream(req.text, req.count, req.temperature,
                                           req.top_k, req.top_p, req.seed):
                    yield "data: " + json.dumps({"text": piece}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    def completion(req: CompletionRequest):
        if req.model != "local":
            return {"error": {"message": "unknown model"}}
        return {"id": "cmpl-local", "object": "text_completion",
                "model": req.model,
                "choices": [{"index": 0, "text": engine.generate(
                    req.prompt, req.count, req.temperature, req.top_k,
                    req.top_p, req.seed), "finish_reason": "length"}]}

    @app.post("/v1/chat/completions")
    def chat_completion(req: ChatRequest):
        if req.model != "local":
            return {"error": {"message": "unknown model"}}
        prompt = "\n".join(f"{message.role}: {message.content}"
                           for message in req.messages) + "\nassistant:"
        text = engine.generate(prompt, req.count, req.temperature, req.top_k,
                               req.top_p, req.seed)
        return {"id": "chatcmpl-local", "object": "chat.completion",
                "model": req.model,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": text},
                             "finish_reason": "length"}]}

    return app


if __name__ == "__main__":
    engine = Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))
    uvicorn.run(create_app(engine), host="127.0.0.1", port=30001)
