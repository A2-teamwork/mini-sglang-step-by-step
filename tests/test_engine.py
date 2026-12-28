import os

import pytest
import torch

from mini_sglang import Engine


@pytest.fixture(scope="module")
def engine():
    return Engine(os.environ.get("MODEL", "hf-internal-testing/tiny-random-gpt2"), "cpu")


def test_greedy(engine):
    prompt = "The capital of France is"
    ids = engine.tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        ref = engine.model.generate(**ids, max_new_tokens=8, do_sample=False)
    expected = engine.tokenizer.decode(ref[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    assert engine.generate(prompt, 8) == expected


def test_validation(engine):
    for prompt, count in [("", 3), ("Hello", 0), ("Hello", engine.limit)]:
        with pytest.raises(ValueError):
            engine.generate(prompt, count)
