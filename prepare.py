"""Encode UTF-8 text or JSON Lines as a memory-mappable stream of Alloy tokens."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from alloy.config import EOD, PORTABLE, VOCAB
from tokenizers import Tokenizer


def documents(paths):
    for path in paths:
        with path.open(encoding="utf-8") as f:
            if path.suffix.lower() == ".jsonl":
                for i, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                        raise ValueError(f"{path}:{i} needs a string 'text' field")
                    yield obj["text"]
            else:
                yield f.read()


def prepare(paths, output):
    tok = Tokenizer.from_file(str(PORTABLE / "tokenizer.json"))
    if tok.get_vocab_size() != VOCAB or tok.token_to_id("<|eod|>") != EOD:
        raise ValueError("Unexpected tokenizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = total = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp) / "tokens"
        with partial.open("wb") as f:
            for text in documents(paths):
                if not text.strip():
                    continue
                ids = tok.encode(text, add_special_tokens=False).ids
                ids.append(EOD)
                f.write(np.asarray(ids, dtype="<u2").tobytes())
                total += len(ids)
                count += 1
        if not total:
            raise ValueError("No nonempty documents")
        output.hardlink_to(partial)  # Never overwrite an existing file.
    print(f"{count:,} documents, {total:,} tokens including EOD -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inputs, args.out)
