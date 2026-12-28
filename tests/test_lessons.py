import os

import pytest
import torch

from lessons.mini import Mini

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def mini():
    return Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))


def test_load(mini):
    ids = mini.encode(PROMPT)
    assert ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0
    assert not mini.model.training
    with pytest.raises(ValueError):
        mini.encode(" ")


def test_greedy(mini):
    ids = mini.encode(PROMPT)
    expected = mini.model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        min_new_tokens=4, max_new_tokens=4, do_sample=False,
        eos_token_id=None, pad_token_id=0,
    )
    assert torch.equal(mini.greedy(PROMPT, 4), expected[:, ids.shape[1]:])
    assert mini.greedy(PROMPT, 0).shape == (1, 0)


def test_cache(mini):
    widths = []

    def record(module, args, kwargs):
        widths.append(kwargs["input_ids"].shape[1])

    handle = mini.model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        actual = list(mini.cached(PROMPT, 4))
    finally:
        handle.remove()
    assert widths == [mini.encode(PROMPT).shape[1], 1, 1, 1]
    assert actual == mini.greedy(PROMPT, 4)[0].tolist()


def test_text(mini, monkeypatch):
    from mini_sglang import Engine

    reference = Engine(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"), "cpu")
    assert mini.generate(PROMPT) == reference.generate(PROMPT, 4)
    with pytest.raises(ValueError):
        mini.generate(PROMPT, 0)
    monkeypatch.setattr(mini.model.generation_config, "eos_token_id", [1, 2])
    monkeypatch.setattr(mini, "cached", lambda prompt, count, *args: iter([2, 42]))
    assert mini.generate(PROMPT) == ""


def test_sampling_parameters(mini):
    assert mini.generate(PROMPT, 4, top_k=1) == mini.generate(PROMPT, 4)
    with pytest.raises(ValueError):
        mini.generate(PROMPT, 4, temperature=-1)
    with pytest.raises(ValueError):
        mini.generate(PROMPT, 4, top_p=0)
    with pytest.raises(ValueError):
        mini.generate(PROMPT, 4, top_k=mini.model.config.vocab_size + 1)


def test_seed_reproduces_sampling(mini):
    args = dict(count=4, temperature=1.0, top_k=20, seed=123)
    assert mini.generate(PROMPT, **args) == mini.generate(PROMPT, **args)
    from fastapi.testclient import TestClient
    from lessons.serve import create_app
    with TestClient(create_app(mini)) as client:
        body = {"text": PROMPT, **args}
        assert client.post("/generate", json=body).json() == client.post(
            "/generate", json=body).json()


def test_http(mini):
    from fastapi.testclient import TestClient
    from lessons.serve import create_app

    with TestClient(create_app(mini)) as client:
        result = client.post("/generate", json={"text": PROMPT, "count": 4,
                                                 "top_k": 1})
        assert result.json() == {"text": mini.generate(PROMPT, 4)}
        for body in [{"text": " "}, {"text": PROMPT, "count": 257}]:
            assert client.post("/generate", json=body).status_code == 422


def test_stream(mini):
    pieces = list(mini.stream(PROMPT, 4, top_k=1))
    assert "".join(pieces) == mini.generate(PROMPT, 4, top_k=1)

    from fastapi.testclient import TestClient
    from lessons.serve import create_app
    with TestClient(create_app(mini)) as client:
        response = client.post("/generate/stream", json={"text": PROMPT,
                                                           "count": 4,
                                                           "top_k": 1})
        assert response.status_code == 200
        lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [__import__("json").loads(line[6:])["text"] for line in lines[:-1]]
        assert "".join(chunks) == mini.generate(PROMPT, 4, top_k=1)


def test_openai_completion(mini):
    from fastapi.testclient import TestClient
    from lessons.serve import create_app
    with TestClient(create_app(mini)) as client:
        body = {"model": "local", "prompt": PROMPT, "count": 4, "top_k": 1}
        result = client.post("/v1/completions", json=body)
        assert result.status_code == 200
        assert result.json()["choices"][0]["text"] == mini.generate(PROMPT, 4, top_k=1)


def test_openai_chat_completion(mini):
    from fastapi.testclient import TestClient
    from lessons.serve import create_app
    body = {"model": "local", "messages": [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": PROMPT}], "count": 4, "top_k": 1}
    with TestClient(create_app(mini)) as client:
        result = client.post("/v1/chat/completions", json=body)
        assert result.status_code == 200
        payload = result.json()
        assert payload["choices"][0]["message"]["role"] == "assistant"
        assert payload["choices"][0]["message"]["content"] == mini.generate(
            "system: Answer briefly.\nuser: " + PROMPT + "\nassistant:",
            4, top_k=1)


def test_static_batch(mini):
    prompts = [PROMPT, "The largest planet is"]
    actual = mini.generate_batch(prompts, 4)
    expected = [mini.generate(prompt, 4) for prompt in prompts]
    assert actual == expected
    with pytest.raises(ValueError):
        mini.generate_batch([], 4)


def test_static_batch_cache(mini):
    prompts = [PROMPT, "The largest planet is"]
    assert mini.generate_batch_cached(prompts, 4) == mini.generate_batch(prompts, 4)
    widths = []
    handle = mini.model.register_forward_pre_hook(
        lambda module, args, kwargs: widths.append(kwargs["input_ids"].shape[1]),
        with_kwargs=True)
    try:
        mini.generate_batch_cached(prompts, 4)
    finally:
        handle.remove()
    assert widths == [5, 1, 1, 1]


def test_batch_completion_lifecycle(mini):
    prompts = [PROMPT, "The largest planet is"]
    assert mini.generate_batch_until_eos(prompts, 4) == mini.generate_batch_cached(prompts, 4)
    with pytest.raises(ValueError):
        mini.generate_batch_until_eos([PROMPT, ""], 4)


def test_scheduler_lifecycle(mini):
    from lessons.scheduler import Scheduler, State
    scheduler = Scheduler(mini)
    first = scheduler.submit(PROMPT, 4)
    cancelled = scheduler.submit("The largest planet is", 4)
    assert scheduler.cancel(cancelled.request_id)
    requests = scheduler.run()
    assert [(r.state, r.text) for r in requests] == [
        (State.FINISHED, mini.generate(PROMPT, 4)),
        (State.CANCELLED, ""),
    ]
    assert not scheduler.cancel(first.request_id)


def test_scheduler_batch_execution(mini):
    from lessons.scheduler import Scheduler, State
    scheduler = Scheduler(mini)
    scheduler.submit(PROMPT, 4)
    scheduler.submit("The largest planet is", 4)
    requests = scheduler.run_batch()
    assert all(request.state == State.FINISHED for request in requests)
    assert [request.text for request in requests] == mini.generate_batch_cached(
        [PROMPT, "The largest planet is"], 4)


def test_scheduler_respects_per_request_budget(mini):
    from lessons.scheduler import Scheduler, State
    scheduler = Scheduler(mini)
    scheduler.submit(PROMPT, 2)
    scheduler.submit("The largest planet is", 4)
    requests = scheduler.run_batch()
    assert [request.text for request in requests] == [
        mini.generate(PROMPT, 2), mini.generate("The largest planet is", 4)]
    assert all(request.state == State.FINISHED for request in requests)


def test_active_batch(mini):
    prompts = [PROMPT, "The largest planet is"]
    counts = [2, 4]
    assert mini.generate_batch_active(prompts, counts) == [
        mini.generate(prompts[0], 2), mini.generate(prompts[1], 4)]


def test_compact_batch(mini):
    prompts, counts = [PROMPT, "The largest planet is"], [2, 4]
    assert mini.generate_batch_compact(prompts, counts) == [
        mini.generate(prompts[0], 2), mini.generate(prompts[1], 4)]


def test_block_pool():
    from lessons.kv_manager import BlockPool
    pool = BlockPool(block_count=4, tokens_per_block=4)
    first = pool.reserve(10, 5)
    assert first.blocks == (0, 1)
    assert pool.free_blocks() == 2
    with pytest.raises(MemoryError):
        pool.reserve(11, 12)
    pool.release(10)
    assert pool.free_blocks() == 4
    with pytest.raises(KeyError):
        pool.release(10)


def test_page_table_maps_logical_tokens_to_slots():
    from lessons.kv_manager import BlockPool
    pool = BlockPool(block_count=3, tokens_per_block=4)
    allocation = pool.reserve(7, 9)
    table = pool.page_table(7)
    assert [(slot.block, slot.offset) for slot in table.slots(6)] == [
        (allocation.blocks[0], 0), (allocation.blocks[0], 1),
        (allocation.blocks[0], 2), (allocation.blocks[0], 3),
        (allocation.blocks[1], 0), (allocation.blocks[1], 1)]
    with pytest.raises(IndexError):
        table.slot(12)
    pool.release(7)
    with pytest.raises(KeyError):
        pool.page_table(7)


def test_paged_attention_matches_gathered_attention():
    from lessons.kv_manager import BlockPool
    from lessons.paged_attention import paged_attention
    torch.manual_seed(4)
    pool = BlockPool(block_count=2, tokens_per_block=2)
    allocation = pool.reserve(3, 3)
    table = pool.page_table(3)
    keys = torch.randn(2, 2, 2, 4)
    values = torch.randn_like(keys)
    query = torch.randn(2, 4)
    actual = paged_attention(query, keys, values, table, 3)
    gathered_k = torch.stack([keys[s.block, s.offset] for s in table.slots(3)])
    gathered_v = torch.stack([values[s.block, s.offset] for s in table.slots(3)])
    scores = torch.einsum("hd,thd->ht", query, gathered_k) / (4 ** 0.5)
    expected = torch.einsum("ht,thd->hd", torch.softmax(scores, -1), gathered_v)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert allocation.blocks == (0, 1)


def test_prefix_cache_longest_match_and_lru():
    from lessons.prefix_cache import PrefixCache
    cache = PrefixCache(capacity=2)
    cache.insert([1, 2], "system")
    cache.insert([1, 2, 3], "long")
    assert cache.lookup([1, 2, 3, 9]).value == "long"
    assert cache.lookup([1, 2, 8]).value == "system"
    held = cache.acquire([1, 2, 3])
    cache.insert([7], "new")
    assert cache.lookup([1, 2, 3]).value == "long"
    cache.release(held.tokens)
    with pytest.raises(ValueError):
        cache.release(held.tokens)


def test_scheduler_releases_blocks_on_cancel_and_finish(mini):
    from lessons.kv_manager import BlockPool
    from lessons.scheduler import Scheduler, State
    pool = BlockPool(block_count=4, tokens_per_block=8)
    scheduler = Scheduler(mini, pool)
    first = scheduler.submit(PROMPT, 4)
    cancelled = scheduler.submit("The largest planet is", 4)
    assert pool.free_blocks() < 4
    assert scheduler.cancel(cancelled.request_id)
    assert pool.free_blocks() == 2
    scheduler.run()
    assert first.state == State.FINISHED
    assert first.allocation is None
    assert pool.free_blocks() == 4


def test_scheduler_rejects_when_blocks_are_exhausted(mini):
    from lessons.kv_manager import BlockPool
    from lessons.scheduler import Scheduler
    scheduler = Scheduler(mini, BlockPool(block_count=10, tokens_per_block=1))
    scheduler.submit(PROMPT, 4)
    with pytest.raises(MemoryError):
        scheduler.submit("another request", 4)


def test_scheduler_releases_blocks_on_engine_error(mini):
    from lessons.kv_manager import BlockPool
    from lessons.scheduler import Scheduler, State
    class Broken:
        def encode(self, prompt):
            return torch.ones((1, 1), dtype=torch.long)
        def generate(self, prompt, count):
            raise RuntimeError("decode failed")
    pool = BlockPool(block_count=2, tokens_per_block=4)
    scheduler = Scheduler(Broken(), pool)
    request = scheduler.submit("x", 2)
    scheduler.run()
    assert request.state == State.FAILED
    assert "decode failed" in request.error
    assert pool.free_blocks() == 2


def test_continuous_scheduler_limits_batch_size(mini):
    from lessons.scheduler import Scheduler, State
    scheduler = Scheduler(mini)
    for prompt in [PROMPT, "The largest planet is", "Water freezes at"]:
        scheduler.submit(prompt, 2)
    calls = []
    original = mini.generate_batch_compact
    def record(prompts, counts):
        calls.append(len(prompts))
        return original(prompts, counts)
    mini.generate_batch_compact = record
    try:
        requests = scheduler.run_continuous(max_batch_size=2)
    finally:
        mini.generate_batch_compact = original
    assert calls == [2, 1]
    assert all(request.state == State.FINISHED for request in requests)
