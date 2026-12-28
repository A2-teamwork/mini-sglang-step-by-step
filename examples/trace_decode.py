"""Observe real forward calls without modifying the engine."""
import argparse

from mini_sglang import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=4)
    args = parser.parse_args()
    engine = Engine(args.model_path, device="cpu")
    ids = engine.encode(args.prompt, args.tokens, 0)
    print("prompt ids:", ids.tolist()[0])
    steps = []

    def observe(module, inputs, kwargs, result):
        cache = result.past_key_values
        length = cache.get_seq_length() if hasattr(cache, "get_seq_length") else "?"
        steps.append((kwargs["input_ids"].shape[1], length))

    handle = engine.model.register_forward_hook(observe, with_kwargs=True)
    pieces = []
    try:
        for piece, count, reason in engine.decode(ids, args.tokens, 0):
            width, cached = steps[-1]
            print(f"step={count} input={width} cache={cached} text={piece!r} finish={reason}")
            pieces.append(piece)
    finally:
        handle.remove()
    assert [width for width, _ in steps] == [ids.shape[1]] + [1] * (len(pieces) - 1)
    text = "".join(pieces)
    assert text == engine.generate(args.prompt, args.tokens, 0)
    print("matched Engine.generate:", repr(text))


if __name__ == "__main__":
    main()
