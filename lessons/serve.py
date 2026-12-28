"""Run from the repository root with python -m lessons.serve."""
import os
from threading import Lock

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .mini import Mini


class Request(BaseModel):
    text: str = Field(pattern=r"\S")
    count: int = Field(default=4, ge=1, le=256)


def create_app(engine):
    app = FastAPI()
    lock = Lock()

    @app.post("/generate")
    def generate(req: Request):
        with lock:
            return {"text": engine.generate(req.text, req.count)}

    return app


if __name__ == "__main__":
    engine = Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))
    uvicorn.run(create_app(engine), host="127.0.0.1", port=30001)
