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



    @torch.inference_mode()
    def greedy(self, prompt, count):
        ids = self.encode(prompt)
        start = ids.shape[1]
        for _ in range(count):
            scores = self.model(ids, use_cache=False).logits[:, -1]
            token = scores.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
        return ids[:, start:]


    @torch.inference_mode()
    def cached(self, prompt, count):
        ids = self.encode(prompt)
        cache = None
        for _ in range(count):
            out = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            yield ids.item()


    def generate(self, prompt, count=4):
        if not 1 <= count <= 256:
            raise ValueError("count must be between 1 and 256")
        eos = self.model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        tokens = []
        for token in self.cached(prompt, count):
            if token in stops:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

if __name__ == "__main__":
    mini = Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))
    prompt = "The capital of France is"
    print("prompt ids:", mini.encode(prompt).tolist())
    print("greedy ids:", mini.greedy(prompt, 4).tolist())
    print("cached ids:", list(mini.cached(prompt, 4)))
    print("completion:", repr(mini.generate(prompt)))
