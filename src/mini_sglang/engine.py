"""Single-device causal LM inference, with a per-request KV cache."""
import math
from collections.abc import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


class _Pieces(TextStreamer):
    def __init__(self, tokenizer):
        super().__init__(tokenizer, skip_special_tokens=True)
        self.piece = ""

    def on_finalized_text(self, text, stream_end=False):
        self.piece = text


class Engine:
    def __init__(self, model_path: str, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype="auto" if device == "cuda" else torch.float32
        ).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.limit = min(self.tokenizer.model_max_length,
                         getattr(self.model.config, "max_position_embeddings", 4096))

    def encode(self, prompt: str, max_new_tokens: int, temperature: float, *, chat=False):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if not 1 <= max_new_tokens <= 4096 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected 1..4096 new tokens and non-negative temperature")
        ids = self.tokenizer.encode(prompt, add_special_tokens=not chat, return_tensors="pt")
        if ids.shape[1] == 0 or ids.shape[1] + max_new_tokens > self.limit:
            raise ValueError(f"Require input tokens and a total length <= {self.limit}")
        return ids

    @torch.inference_mode()
    def decode(self, ids, max_new_tokens, temperature) -> Iterator[tuple[str, int, str | None]]:
        # Prefill the entire prompt once, then pass only the latest token.
        ids = ids.to(self.model.device)
        cache = None
        output = _Pieces(self.tokenizer)
        for count in range(1, max_new_tokens + 1):
            result = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError("This model does not return a KV cache")
            logits = result.logits[:, -1].float()
            del result
            if temperature:
                probs = torch.softmax((logits - logits.amax(-1, keepdim=True)) / temperature, -1)
                ids = torch.multinomial(probs, 1)
            else:
                ids = logits.argmax(-1, keepdim=True)
            stopped = ids.item() in self.eos
            reason = "stop" if stopped else "length" if count == max_new_tokens else None
            piece = ""
            if not stopped:
                output.put(ids.cpu())
                piece = output.piece
            if reason:
                output.end()
                piece += output.piece
            yield piece, count, reason
            if reason:
                return

    def generate(self, prompt: str, max_new_tokens: int = 32, temperature: float = 0) -> str:
        ids = self.encode(prompt, max_new_tokens, temperature)
        return "".join(text for text, _, _ in self.decode(ids, max_new_tokens, temperature))
