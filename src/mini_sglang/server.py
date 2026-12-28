"""One resident model, one active decode, HTTP and SSE transports."""
import argparse
import asyncio
import json
import time
import uuid
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import iterate_in_threadpool

from .engine import Engine


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_new_tokens: int = Field(32, ge=1, le=4096)
    temperature: float = Field(0, ge=0, le=10)


class Generate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    sampling_params: Params = Field(default_factory=Params)
    stream: bool = False


class Completion(Params):
    model: str
    max_new_tokens: int = Field(32, alias="max_tokens", ge=1, le=4096)
    stream: bool = False


class Text(Completion):
    prompt: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class Chat(Completion):
    messages: list[Message] = Field(min_length=1)


def create_app(engine: Engine, name: str = "local") -> FastAPI:
    app = FastAPI(title="mini-sglang")
    lock = asyncio.Lock()
    started = int(time.time())

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model",
                                            "created": started, "owned_by": "local"}]}

    async def serve(req: Generate | Text | Chat):
        native, chat = isinstance(req, Generate), isinstance(req, Chat)
        if not native and req.model != name:
            raise HTTPException(404, "Unknown model. Check /v1/models.")
        params = req.sampling_params if native else req
        try:
            if chat:
                if not engine.tokenizer.chat_template:
                    raise HTTPException(400, "Use a chat model or /v1/completions")
                prompt = engine.tokenizer.apply_chat_template(
                    [m.model_dump() for m in req.messages], tokenize=False,
                    add_generation_prompt=True
                )
            else:
                prompt = req.text if native else req.prompt
            ids = engine.encode(prompt, params.max_new_tokens, params.temperature, chat=chat)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        key = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        size = ids.shape[1]

        def response(text, count, reason):
            if native:
                return {"text": text, "meta_info": {"prompt_tokens": size,
                        "completion_tokens": count, "finish_reason": reason}}
            choice = {"index": 0, "finish_reason": reason}
            kind = "text_completion"
            if chat:
                kind = "chat.completion.chunk" if req.stream else "chat.completion"
                msg = {"content": text}
                if not req.stream or count == 0:
                    msg["role"] = "assistant"
                choice["delta" if req.stream else "message"] = msg
            else:
                choice["text"] = text
            data = {"id": key, "created": created, "model": name,
                    "object": kind, "choices": [choice]}
            if not req.stream:
                data["usage"] = {"prompt_tokens": size, "completion_tokens": count,
                                 "total_tokens": size + count}
            return data

        async def results():
            async with lock:
                tokens = engine.decode(ids, params.max_new_tokens, params.temperature)
                try:
                    async for item in iterate_in_threadpool(tokens):
                        yield item
                finally:
                    tokens.close()

        if req.stream:
            async def events():
                if chat:
                    yield "data: " + json.dumps(response("", 0, None)) + "\n\n"
                total = ""
                async for piece, count, reason in results():
                    if piece or reason:
                        if native:
                            total += piece
                        data = response(total if native else piece, count, reason)
                        yield "data: " + json.dumps(data) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        parts = []
        async for piece, count, reason in results():
            parts.append(piece)
        return response("".join(parts), count, reason)

    @app.post("/generate")
    async def generate(req: Generate):
        return await serve(req)

    @app.post("/v1/completions")
    async def complete(req: Text):
        return await serve(req)

    @app.post("/v1/chat/completions")
    async def chat_complete(req: Chat):
        return await serve(req)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local directory or Hugging Face ID")
    parser.add_argument("--served-model-name", default="local")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    engine = Engine(args.model_path, args.device)
    uvicorn.run(create_app(engine, args.served_model_name), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
