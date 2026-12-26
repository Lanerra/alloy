"""Generate a completion from an exported directory or the downloaded Base release."""

import argparse
from pathlib import Path

from alloy.config import PORTABLE, Config, load_weights
from alloy.inference import generate
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, help="model.safetensors")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", default="The first time I saw the ocean,")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    config = Config.read(a.config)
    tok = Tokenizer.from_file(str(PORTABLE / "tokenizer.json"))
    ids = tok.encode(a.prompt, add_special_tokens=False).ids
    if not ids or a.tokens < 1 or len(ids) + a.tokens > config.max_len:
        p.error("use a nonempty prompt and positive token budget within max_len")
    model = config.build()
    load_weights(model, a.weights)
    model.to(a.device).eval()
    result = generate(model, ids, max_new_tokens=a.tokens, amp_bf16=False)
    print(tok.decode(ids + result["out_ids"], skip_special_tokens=True))


if __name__ == "__main__":
    main()
