"""Run against an already started local mini-sglang instance."""
import json
import sys
from urllib.request import urlopen

url = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "30000")


def post(route, data):
    from urllib.request import Request
    req = Request(url + route, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return urlopen(req, timeout=90)


assert json.load(urlopen(url + "/health", timeout=10))["status"] == "ok"
model = json.load(urlopen(url + "/v1/models", timeout=10))["data"][0]["id"]
prompt = "The capital of France is"
body = {"text": prompt, "sampling_params": {"max_new_tokens": 12}}
with post("/generate", body) as response:
    result = json.load(response)
print(result)
with post("/v1/completions", {"model": model, "prompt": prompt,
                              "max_tokens": 12, "stream": True}) as response:
    events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
assert events.pop() == b"[DONE]"
assert "".join(json.loads(e)["choices"][0]["text"] for e in events) == result["text"]
print(f"HTTP smoke OK ({len(events)} SSE events)")
