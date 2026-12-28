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


    def _select(self, logits, temperature=0, top_k=0, top_p=1.0, generator=None):
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)
        scores = logits / temperature
        if top_k:
            values = torch.topk(scores, top_k, dim=-1).values[:, -1:]
            scores = scores.masked_fill(scores < values, float("-inf"))
        if top_p < 1.0:
            values, indices = torch.sort(scores, descending=True, dim=-1)
            probs = torch.softmax(values, dim=-1)
            remove = torch.cumsum(probs, dim=-1) - probs > top_p
            values = values.masked_fill(remove, float("-inf"))
            scores = torch.full_like(scores, float("-inf"))
            scores.scatter_(1, indices, values)
        return torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=generator)

    @torch.inference_mode()
    def cached(self, prompt, count, temperature=0, top_k=0, top_p=1.0, seed=None):
        if not 0 <= temperature <= 10:
            raise ValueError("temperature must be between 0 and 10")
        if not 0 <= top_k <= self.model.config.vocab_size:
            raise ValueError("top_k is outside the vocabulary")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        ids = self.encode(prompt)
        cache = None
        for _ in range(count):
            out = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            ids = self._select(out.logits[:, -1], temperature, top_k, top_p, generator)
            yield ids.item()


    def generate(self, prompt, count=4, temperature=0, top_k=0, top_p=1.0, seed=None):
        if not 1 <= count <= 256:
            raise ValueError("count must be between 1 and 256")
        eos = self.model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        tokens = []
        for token in self.cached(prompt, count, temperature, top_k, top_p, seed):
            if token in stops:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def stream(self, prompt, count=4, temperature=0, top_k=0, top_p=1.0, seed=None):
        """Yield text fragments while the cached decoder is running."""
        pieces = []
        for token in self.cached(prompt, count, temperature, top_k, top_p, seed):
            pieces.append(token)
            text = self.tokenizer.decode(pieces, skip_special_tokens=True)
            previous = self.tokenizer.decode(pieces[:-1], skip_special_tokens=True)
            yield text[len(previous):]

    @torch.inference_mode()
    def generate_batch(self, prompts, count=4):
        """Decode equal-length requests together without a KV cache yet."""
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("prompts must be a non-empty list of non-empty strings")
        if not 1 <= count <= 256:
            raise ValueError("count must be between 1 and 256")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        batch = self.tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids = batch.input_ids
        attention_mask = batch.attention_mask
        start = input_ids.shape[1]
        for _ in range(count):
            logits = self.model(input_ids=input_ids,
                                attention_mask=attention_mask).logits[:, -1]
            token = logits.argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, token], dim=1)
            attention_mask = torch.cat([attention_mask,
                                        torch.ones_like(token)], dim=1)
        return [self.tokenizer.decode(row[start:], skip_special_tokens=True)
                for row in input_ids]

    @torch.inference_mode()
    def generate_batch_cached(self, prompts, count=4):
        """Static batch decoding with one KV cache shared across batch rows."""
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("prompts must be a non-empty list of non-empty strings")
        counts = [count] * len(prompts) if isinstance(count, int) else list(count)
        if len(counts) != len(prompts) or any(not 1 <= value <= 256 for value in counts):
            raise ValueError("each count must be between 1 and 256")
        count = max(counts)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        batch = self.tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids, mask = batch.input_ids, batch.attention_mask
        cache = None
        generated = []
        for _ in range(count):
            out = self.model(input_ids=input_ids, attention_mask=mask,
                             past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            input_ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            mask = torch.cat([mask, torch.ones_like(input_ids)], dim=1)
            generated.append(input_ids)
        tokens = torch.cat(generated, dim=1)
        return [self.tokenizer.decode(row[:counts[index]], skip_special_tokens=True)
                for index, row in enumerate(tokens)]

    @torch.inference_mode()
    def generate_batch_until_eos(self, prompts, count=4):
        """Track per-row completion while retaining a rectangular batch."""
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("prompts must be a non-empty list of non-empty strings")
        if not 1 <= count <= 256:
            raise ValueError("count must be between 1 and 256")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        batch = self.tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids, mask = batch.input_ids, batch.attention_mask
        cache = None
        generated = [[] for _ in prompts]
        finished = torch.zeros(len(prompts), dtype=torch.bool)
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        for _ in range(count):
            out = self.model(input_ids=input_ids, attention_mask=mask,
                             past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_ids = out.logits[:, -1].argmax(dim=-1)
            for row, token in enumerate(next_ids.tolist()):
                if not finished[row] and token not in stops:
                    generated[row].append(token)
                elif token in stops:
                    finished[row] = True
            if finished.all():
                break
            input_ids = next_ids.masked_fill(finished, self.tokenizer.pad_token_id).unsqueeze(1)
            mask = torch.cat([mask, (~finished).to(mask.dtype).unsqueeze(1)], dim=1)
        return [self.tokenizer.decode(tokens, skip_special_tokens=True)
                for tokens in generated]

    @torch.inference_mode()
    def generate_batch_active(self, prompts, counts):
        """Decode only active rows and scatter results back to request order."""
        if not prompts or len(prompts) != len(counts):
            raise ValueError("prompts and counts must have the same non-zero length")
        if any(not prompt.strip() or not 1 <= value <= 256 for prompt, value in zip(prompts, counts)):
            raise ValueError("invalid prompt or count")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        rows = list(range(len(prompts)))
        generated = [[] for _ in prompts]
        active_prompts = list(prompts)
        active_counts = list(counts)
        while rows:
            batch = self.tokenizer(active_prompts, padding=True, return_tensors="pt")
            ids, mask = batch.input_ids, batch.attention_mask
            cache = None
            for step in range(max(active_counts)):
                out = self.model(input_ids=ids, attention_mask=mask,
                                 past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_ids = out.logits[:, -1].argmax(dim=-1)
                for local, token in enumerate(next_ids.tolist()):
                    if step < active_counts[local]:
                        generated[rows[local]].append(token)
                ids = next_ids.unsqueeze(1)
                mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
            finished = [local for local, budget in enumerate(active_counts)
                        if budget <= 0]
            if not finished:
                break
            for local in reversed(finished):
                rows.pop(local)
                active_prompts.pop(local)
                active_counts.pop(local)
        return [self.tokenizer.decode(tokens, skip_special_tokens=True)
                for tokens in generated]

    @torch.inference_mode()
    def generate_batch_compact(self, prompts, counts):
        """Compact finished rows between decoding rounds.

        This first dynamic version recomputes active sequences. It makes the
        scheduler boundary visible before cache-row compaction is introduced.
        """
        if not prompts or len(prompts) != len(counts):
            raise ValueError("prompts and counts must have the same non-zero length")
        if any(not prompt.strip() or not 1 <= value <= 256 for prompt, value in zip(prompts, counts)):
            raise ValueError("invalid prompt or count")
        active = list(range(len(prompts)))
        sequences = [self.encode(prompt) for prompt in prompts]
        generated = [[] for _ in prompts]
        remaining = list(counts)
        while active:
            rows = [sequences[index][0] for index in active]
            width = max(row.shape[0] for row in rows)
            pad = self.tokenizer.pad_token_id or 0
            batch = torch.full((len(rows), width), pad, dtype=rows[0].dtype)
            mask = torch.zeros_like(batch)
            for local, row in enumerate(rows):
                batch[local, -row.shape[0]:] = row
                mask[local, -row.shape[0]:] = 1
            logits = self.model(batch, attention_mask=mask).logits[:, -1]
            next_ids = logits.argmax(dim=-1).tolist()
            next_active = []
            for local, index in enumerate(active):
                generated[index].append(next_ids[local])
                sequences[index] = torch.cat([
                    sequences[index], torch.tensor([[next_ids[local]]])], dim=1)
                remaining[index] -= 1
                if remaining[index] > 0:
                    next_active.append(index)
            active = next_active
        return [self.tokenizer.decode(tokens, skip_special_tokens=True)
                for tokens in generated]

if __name__ == "__main__":
    mini = Mini(os.getenv("MODEL", "hf-internal-testing/tiny-random-gpt2"))
    prompt = "The capital of France is"
    print("prompt ids:", mini.encode(prompt).tolist())
    print("greedy ids:", mini.greedy(prompt, 4).tolist())
    print("cached ids:", list(mini.cached(prompt, 4)))
    print("completion:", repr(mini.generate(prompt)))
