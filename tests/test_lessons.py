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
