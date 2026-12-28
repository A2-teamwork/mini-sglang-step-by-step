"""Build a small inference engine one change at a time."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Mini:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path).eval()

    def encode(self, prompt):
        if not prompt.strip():
            raise ValueError("empty prompt")
        return self.tokenizer.encode(prompt, return_tensors="pt")


if __name__ == "__main__":
    mini = Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))
    prompt = "The capital of France is"
    print("prompt ids:", mini.encode(prompt).tolist())
