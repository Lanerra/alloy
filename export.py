"""Write a local Transformers text-completion folder from a training checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from alloy.config import PORTABLE, Config
from safetensors.torch import save_file
from train import digest


def export(checkpoint, output):
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    config = Config(**state["identity"]["config"])
    if digest(PORTABLE / "tokenizer.json") != state["identity"]["tokenizer_sha256"]:
        raise ValueError("tokenizer differs from the one used for training")
    model = config.build()
    model.load_state_dict(state["model"], strict=True)
    output.mkdir(parents=True, exist_ok=False)
    for name in (
        "tokenizer.json",
        "special_tokens_map.json",
        "generation_config.json",
        "configuration_alloy.py",
        "modeling_alloy.py",
    ):
        shutil.copyfile(PORTABLE / name, output / name)
    tok = json.loads((PORTABLE / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok["model_max_length"] = config.max_len
    (output / "tokenizer_config.json").write_text(json.dumps(tok, indent=2) + "\n")
    (output / "config.json").write_text(json.dumps(config.hf_config(), indent=2) + "\n")
    weights = model.state_dict()
    if config.tie_embeddings:
        del weights["lm_head.weight"]  # Shared with embedding.weight, restored on load.
    save_file(weights, output / "model.safetensors", metadata={"format": "pt"})
    print(f"Exported step {state['step']} to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.out)
