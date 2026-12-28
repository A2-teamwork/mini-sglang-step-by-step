import json
import os

import pytest
from fastapi.testclient import TestClient

from mini_sglang.server import Engine, create_app


@pytest.fixture(scope="module")
def service():
    engine = Engine(os.environ.get("MODEL", "hf-internal-testing/tiny-random-gpt2"), "cpu")
    with TestClient(create_app(engine)) as client:
        yield client, engine


def test_routes(service):
    client, _ = service
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").json()["data"][0]["id"] == "local"
    assert client.post("/generate", json={"text": ""}).status_code == 400
    assert client.post("/v1/completions", json={"model": "x", "prompt": "a"}).status_code == 404
    assert client.post("/generate", json={"text": "a", "sampling_params":
                                          {"max_new_tokens": 0}}).status_code == 422


def test_completion(service):
    client, _ = service
    prompt = "The capital of France is"
    data = {"model": "local", "prompt": prompt, "max_tokens": 8}
    ref = client.post("/v1/completions", json=data).json()
    native = client.post("/generate", json={"text": prompt, "sampling_params":
                                           {"max_new_tokens": 8}}).json()
    assert native["text"] == ref["choices"][0]["text"]
    assert native["meta_info"]["completion_tokens"] == ref["usage"]["completion_tokens"]
    assert chunks(client, "/v1/completions", data, False) == native["text"]


def chunks(client, path, body, chat):
    lines = client.post(path, json={**body, "stream": True}).text.strip().split("\n\n")
    assert lines.pop() == "data: [DONE]"
    choices = [json.loads(line[6:])["choices"][0] for line in lines]
    assert choices[-1]["finish_reason"] in ("stop", "length")
    return "".join(c["delta"]["content"] if chat else c["text"] for c in choices)


def test_chat(service, monkeypatch):
    client, engine = service
    path = "/v1/chat/completions"
    body = {"model": "local", "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 5}
    monkeypatch.setattr(engine.tokenizer, "chat_template", None)
    assert client.post(path, json=body).status_code == 400
    monkeypatch.setattr(engine.tokenizer, "chat_template", "{{ messages[0].content }}")
    result = client.post(path, json=body).json()
    assert chunks(client, path, body, True) == result["choices"][0]["message"]["content"]
